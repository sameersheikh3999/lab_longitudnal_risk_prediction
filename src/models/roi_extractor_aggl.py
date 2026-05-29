"""
Alignment-guided top-K ROI extraction from a temporal difference map.

Crops regions from the *current* mammogram; resizes each crop to (roi_size, roi_size).
Uses smoothed salience + greedy peak suppression with minimum center separation.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def extract_topk_rois(
    image: torch.Tensor,
    diff_map: torch.Tensor,
    top_k: int = 4,
    roi_size: int = 224,
    smooth_kernel: int = 5,
    min_center_distance: float | None = None,
    return_boxes: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        image: (B, C, H, W) current mammogram.
        diff_map: (B, 1, H, W) or (B, C, H, W); resized to image spatial size if needed.
        top_k: K ROIs per sample.
        roi_size: output square side (interpolate if crop extent differs).
        smooth_kernel: odd kernel for average smoothing of salience.
        min_center_distance: min pixel distance between ROI centers; default max(16, roi_size/8).

    Returns:
        (B, K, C, roi_size, roi_size), or with ``return_boxes=True`` a tuple
        ``(rois, boxes)`` where boxes are xyxy pixel coords on the input image, shape (B, K, 4).
    """
    if image.dim() != 4 or diff_map.dim() != 4:
        raise ValueError(f"Expected 4D tensors, got image {image.shape}, diff_map {diff_map.shape}")
    B, C_img, H, W = image.shape
    if diff_map.shape[0] != B:
        raise ValueError(f"Batch mismatch: image B={B}, diff_map B={diff_map.shape[0]}")
    if diff_map.shape[2] != H or diff_map.shape[3] != W:
        diff_map = F.interpolate(diff_map, size=(H, W), mode="bilinear", align_corners=False)

    sal = diff_map
    if sal.shape[1] != 1:
        sal = sal.abs().mean(dim=1, keepdim=True)

    flat = sal.view(B, -1)
    smin = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    smax = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
    sal = (sal - smin) / (smax - smin + 1e-6)

    pad = smooth_kernel // 2
    sal_smooth = F.avg_pool2d(sal, kernel_size=smooth_kernel, stride=1, padding=pad)

    if min_center_distance is None:
        min_center_distance = float(max(16.0, roi_size / 8.0))

    half = roi_size // 2
    device = image.device
    dtype = image.dtype
    out = torch.empty(B, top_k, C_img, roi_size, roi_size, device=device, dtype=dtype)
    boxes_t = (
        torch.zeros(B, top_k, 4, device=device, dtype=torch.float32)
        if return_boxes
        else None
    )

    yy = torch.arange(H, device=device, dtype=torch.float32).view(H, 1).expand(H, W)
    xx = torch.arange(W, device=device, dtype=torch.float32).view(1, W).expand(H, W)

    def crop_resize(ib: int, y: int, x: int) -> tuple[torch.Tensor, torch.Tensor]:
        y1 = max(0, min(int(y) - half, max(0, H - roi_size)))
        x1 = max(0, min(int(x) - half, max(0, W - roi_size)))
        ph = min(roi_size, H - y1)
        pw = min(roi_size, W - x1)
        patch = image[ib : ib + 1, :, y1 : y1 + ph, x1 : x1 + pw]
        box = torch.tensor(
            [float(x1), float(y1), float(x1 + pw), float(y1 + ph)],
            device=device,
            dtype=torch.float32,
        )
        if patch.shape[2] != roi_size or patch.shape[3] != roi_size:
            patch = F.interpolate(
                patch.float(), size=(roi_size, roi_size), mode="bilinear", align_corners=False
            ).to(dtype)
        return patch.squeeze(0), box

    for b in range(B):
        m = sal_smooth[b, 0].clone()
        centers: list[tuple[float, float]] = []
        patches: list[torch.Tensor] = []
        batch_boxes: list[torch.Tensor] = []
        max_attempts = max(top_k * 50, H * W)

        for attempt in range(max_attempts):
            if len(patches) >= top_k:
                break
            flat_m = m.view(-1)
            if flat_m.max() <= -0.5:
                break
            idx = int(flat_m.argmax().item())
            y = idx // W
            x = idx % W

            cy = float(y)
            cx = float(x)
            ok = True
            for py, px in centers:
                if ((cy - py) ** 2 + (cx - px) ** 2) ** 0.5 < min_center_distance:
                    ok = False
                    break
            if not ok:
                m[y, x] = -1.0
                continue

            centers.append((cy, cx))
            patch_i, box_i = crop_resize(b, y, x)
            patches.append(patch_i)
            if return_boxes:
                batch_boxes.append(box_i)

            dist_sq = (yy - cy) ** 2 + (xx - cx) ** 2
            m = torch.where(dist_sq < min_center_distance ** 2, torch.full_like(m, -1.0), m)

        if len(patches) == 0:
            fb = F.interpolate(
                image[b : b + 1].float(), size=(roi_size, roi_size), mode="bilinear", align_corners=False
            ).squeeze(0).to(dtype)
            patches.append(fb)
            if return_boxes:
                batch_boxes.append(
                    torch.tensor([0.0, 0.0, float(W), float(H)], device=device, dtype=torch.float32)
                )
        last = patches[-1]
        last_box = batch_boxes[-1] if return_boxes and batch_boxes else None
        while len(patches) < top_k:
            patches.append(last.clone())
            if return_boxes and last_box is not None:
                batch_boxes.append(last_box.clone())

        out[b] = torch.stack(patches[:top_k], dim=0)
        if return_boxes and boxes_t is not None:
            boxes_t[b] = torch.stack(batch_boxes[:top_k], dim=0)

    if return_boxes:
        return out, boxes_t
    return out
