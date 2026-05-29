"""
Temporal difference map, top-K spatial ROIs, patch extraction, and ROI feature aggregation
for the longitudinal risk prediction model (vectorized, batch-friendly).
"""
from __future__ import annotations

from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align


def compute_difference_map(
    a: torch.Tensor,
    b: torch.Tensor,
    normalize: Literal["zscore", "minmax", "none"] = "zscore",
) -> torch.Tensor:
    """
    Spatial temporal difference: a - b, optionally per-map normalized.

    Args:
        a, b: (B, C, H, W) same shape
        normalize: 'zscore' (per map, spatial), 'minmax' (per map), or 'none'
    """
    diff = a - b
    if normalize == "none":
        return diff
    if normalize == "zscore":
        m = diff.mean(dim=(2, 3), keepdim=True)
        s = diff.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return (diff - m) / s
    if normalize == "minmax":
        dmin = diff.amin(dim=(2, 3), keepdim=True)
        dmax = diff.amax(dim=(2, 3), keepdim=True)
        return (diff - dmin) / (dmax - dmin + 1e-6)
    raise ValueError(f"Unknown normalize: {normalize}")


def select_topk_flat_indices(
    importance: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """
    From importance map (B, 1, H, W) or (B, C, H, W), return flat indices in [0, H*W).

    Args:
        importance: (B, 1, H, W) or (B, C, H, W) — C will be mean-reduced to (B, 1, H, W)
        k: number of cells to pick per sample
    """
    if importance.dim() != 4:
        raise ValueError("importance must be 4D (B, C, H, W)")
    B, c, H, W = importance.shape
    if c != 1:
        importance = importance.abs().mean(dim=1, keepdim=True)
    flat = importance.view(B, H * W)
    k_eff = min(k, H * W)
    _, top_idx = torch.topk(flat, k_eff, dim=1)  # (B, k_eff)
    if k_eff < k:
        # pad with last index (rare: tiny feature maps)
        pad = k - k_eff
        top_idx = torch.cat(
            [top_idx, top_idx[:, -1:].expand(-1, pad)], dim=1
        )
    return top_idx  # (B, k)


# Backwards-compatible name for the same operation
select_topk_regions = select_topk_flat_indices


def _flat_to_yx(flat: torch.Tensor, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    y = flat // w
    x = flat % w
    return y, x


def extract_square_patches_roi_align(
    x: torch.Tensor,
    flat_idx: torch.Tensor,
    patch_size: int,
) -> torch.Tensor:
    """
    Extract per-sample top-K square patches (aligned to pixel grid) using roi_align.

    Args:
        x: (B, C, H, W)
        flat_idx: (B, K) long tensor, indices in row-major (H*W) order
        patch_size: side length in **same** spatial resolution as `x`
    Returns:
        (B, K, C, patch_size, patch_size)
    """
    B, c, H, W = x.shape
    _, K = flat_idx.shape
    y_idx, x_idx = _flat_to_yx(flat_idx, W)
    half = patch_size // 2
    y1 = (y_idx - half).clamp(0, H - patch_size)
    x1 = (x_idx - half).clamp(0, W - patch_size)
    y2 = y1 + patch_size
    x2 = x1 + patch_size
    if H < patch_size or W < patch_size:
        raise ValueError(
            f"patch_size {patch_size} larger than feature map {H}x{W}; "
            "use smaller --roi_patch_size or feature-space ROIs."
        )
    arange_b = (
        torch.arange(B, device=x.device, dtype=flat_idx.dtype)
        .view(B, 1)
        .expand(B, K)
    )
    # roi_align: [N, 5] = batch_idx, x1, y1, x2, y2 in pixel units
    rois = torch.stack(
        [
            arange_b.reshape(-1).to(torch.float32),
            x1.reshape(-1).to(torch.float32),
            y1.reshape(-1).to(torch.float32),
            x2.reshape(-1).to(torch.float32),
            y2.reshape(-1).to(torch.float32),
        ],
        dim=1,
    )
    out = roi_align(
        x,
        rois,
        output_size=(patch_size, patch_size),
        aligned=True,
    )
    return out.view(B, K, c, patch_size, patch_size)


extract_patches = extract_square_patches_roi_align


def fuse_features(
    f_cur: torch.Tensor,
    f_pri_aligned: torch.Tensor,
    f_diff_global_t: torch.Tensor,
    f_roi: torch.Tensor,
) -> torch.Tensor:
    """Concat global + temporal-difference (time-encoded) + ROI vector for the fused risk head."""
    return torch.cat([f_cur, f_pri_aligned, f_diff_global_t, f_roi], dim=1)


def encode_rois(encoder: nn.Module, patches: torch.Tensor) -> torch.Tensor:
    """Alias: encode a batch of (B, K, C, H, W) patches; returns (B, K, D)."""
    return encode_patches_with_encoder(encoder, patches)


def encode_patches_with_encoder(
    encoder: nn.Module,
    patches: torch.Tensor,
) -> torch.Tensor:
    """
    Run shared encoder on stacked patches; global-pool to one vector per patch.

    Args:
        patches: (B, K, C, H, W)
    Returns:
        (B, K, D) where D is encoder feature channel size (e.g. 512)
    """
    B, K, c, h, w = patches.shape
    y = encoder(patches.reshape(B * K, c, h, w))
    z = F.adaptive_avg_pool2d(y, 1).flatten(1)
    D = z.size(1)
    return z.view(B, K, D)


def fuse_feature_rois(
    f_cur: torch.Tensor,
    f_pri: torch.Tensor,
) -> torch.Tensor:
    """
    Per-ROI pair fusion before aggregation: mean of two 512-vectors (B, K, D).
    """
    return 0.5 * (f_cur + f_pri)


def compute_roi_salience_map(
    diff: torch.Tensor,
    reference: Optional[torch.Tensor],
    mode: str,
) -> torch.Tensor:
    """
    Spatial importance map (B, 1, H, W) for top-K ROI selection.

    Args:
        diff: Temporal difference map (B, C, H, W), typically current − aligned prior.
        reference: Optional second map at the same resolution (e.g. current image or features).
        mode:
            - ``diff_abs_mean``: channel-mean absolute difference (original behavior).
            - ``diff_sq_mean``: emphasize larger discrepancies.
            - ``diff_times_structure``: |diff| averaged over channels, multiplied by |reference|
              so salience peaks where both structure and temporal change exist.
    """
    if mode == "diff_abs_mean":
        return diff.abs().mean(dim=1, keepdim=True)
    if mode == "diff_sq_mean":
        return (diff ** 2).mean(dim=1, keepdim=True)
    if mode == "diff_times_structure":
        if reference is None:
            raise ValueError("diff_times_structure requires ``reference`` (e.g. current image/features).")
        sal = diff.abs().mean(dim=1, keepdim=True)
        struct = reference.abs().mean(dim=1, keepdim=True)
        return sal * struct
    raise ValueError(
        f"Unknown roi_importance_mode: {mode}. "
        "Expected diff_abs_mean | diff_sq_mean | diff_times_structure."
    )


def run_roi_image_branch(
    encoder: nn.Module,
    img_cur: torch.Tensor,
    img_warp: torch.Tensor,
    roi_aggregator: nn.Module,
    topk: int,
    patch_size: int,
    diff_map_normalize: str,
    roi_importance_mode: str = "diff_abs_mean",
    time_gap: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build ROI context from current vs warped (aligned) images. Returns (B, D) aggregated vector.
    """
    diff = compute_difference_map(img_cur, img_warp, diff_map_normalize)
    ref = img_cur if roi_importance_mode == "diff_times_structure" else None
    importance = compute_roi_salience_map(diff, ref, roi_importance_mode)
    top_idx = select_topk_flat_indices(importance, topk)
    p_cur = extract_square_patches_roi_align(img_cur, top_idx, patch_size)
    p_warp = extract_square_patches_roi_align(img_warp, top_idx, patch_size)
    e_cur = encode_rois(encoder, p_cur)
    e_warp = encode_rois(encoder, p_warp)
    return roi_aggregator(e_cur, e_warp, time_gap)


def run_roi_feature_branch(
    encoder: nn.Module,
    feat2rgb: nn.Module,
    f_cur: torch.Tensor,
    f_warp: torch.Tensor,
    roi_aggregator: nn.Module,
    topk: int,
    patch_size: int,
    diff_map_normalize: str,
    roi_importance_mode: str = "diff_abs_mean",
    time_gap: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    ROI on ResNet18 feature maps: project to 3 channels, then use same image encoder.
    """
    diff = compute_difference_map(f_cur, f_warp, diff_map_normalize)
    ref = f_cur if roi_importance_mode == "diff_times_structure" else None
    importance = compute_roi_salience_map(diff, ref, roi_importance_mode)
    top_idx = select_topk_flat_indices(importance, topk)
    p_cur = extract_square_patches_roi_align(f_cur, top_idx, patch_size)
    p_warp = extract_square_patches_roi_align(f_warp, top_idx, patch_size)
    B, K, c, h, w = p_cur.shape
    rgb_cur = feat2rgb(p_cur.reshape(B * K, c, h, w))
    rgb_warp = feat2rgb(p_warp.reshape(B * K, c, h, w))
    e_cur = encode_rois(encoder, rgb_cur.view(B, K, 3, h, w))
    e_warp = encode_rois(encoder, rgb_warp.view(B, K, 3, h, w))
    return roi_aggregator(e_cur, e_warp, time_gap)


class RoiAggregator(nn.Module):
    """
    Pool K local ROI descriptors into one vector.

    ``pair_encoding``:
        - ``mean``: average current vs warped patch embeddings (baseline).
        - ``delta_cat``: concat ``[e_cur, e_warp - e_cur]`` then Linear → D (emphasizes local change).

    Optional ``time_conditioning``: FiLM-like scaling/shift on the pooled vector from ``time_gap``
    (years between exams), so ROI aggregation can depend on longitudinal spacing.
    """

    def __init__(
        self,
        dim: int = 512,
        mode: str = "attention",
        pair_encoding: str = "mean",
        time_conditioning: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.mode = mode
        self.pair_encoding = pair_encoding
        self.time_conditioning = time_conditioning

        self.score: Optional[nn.Linear]
        if mode == "attention":
            self.score = nn.Linear(dim, 1)
        else:
            self.score = None

        if pair_encoding == "mean":
            self.pair_proj = None
        elif pair_encoding == "delta_cat":
            self.pair_proj = nn.Linear(2 * dim, dim)
        else:
            raise ValueError(f"Unknown pair_encoding: {pair_encoding}")

        if time_conditioning:
            self.time_film = nn.Sequential(
                nn.Linear(1, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 2),
            )
        else:
            self.time_film = None

    def forward(
        self,
        e_cur: torch.Tensor,
        e_warp: torch.Tensor,
        time_gap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.pair_encoding == "mean":
            h = fuse_feature_rois(e_cur, e_warp)
        else:
            delta = e_warp - e_cur
            h = self.pair_proj(torch.cat([e_cur, delta], dim=-1))  # type: ignore[operator]

        if self.mode == "mean":
            out = h.mean(dim=1)
        else:
            assert self.score is not None
            logits = self.score(h).squeeze(-1)
            w = torch.softmax(logits, dim=1).unsqueeze(-1)
            out = (w * h).sum(dim=1)

        if self.time_conditioning and time_gap is not None and self.time_film is not None:
            tg = time_gap.to(device=out.device, dtype=out.dtype).reshape(-1, 1)
            gb = self.time_film(tg)
            gamma = torch.tanh(gb[:, :1])
            beta = gb[:, 1:2]
            out = out * (1.0 + gamma) + beta

        return out
