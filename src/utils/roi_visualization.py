"""
Optional ROI overlays for AGGL (difference-guided top-K boxes on current mammogram).
"""
from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from src.models.roi_extractor_aggl import extract_topk_rois


def _batch_plane_gray(img_bchw: torch.Tensor, index: int) -> torch.Tensor:
    """(B,C,H,W) -> single-plane grayscale (H,W) float CPU."""
    x = img_bchw[index].detach().float().cpu()
    if x.dim() != 3:
        raise ValueError(f"Expected (C,H,W) slice, got {tuple(x.shape)}")
    if x.shape[0] == 3:
        x = x.mean(dim=0)
    else:
        x = x[0]
    lo, hi = float(x.min()), float(x.max())
    x = (x - lo) / (hi - lo + 1e-6)
    return x


def save_aggl_roi_panel(
    current_bchw: torch.Tensor,
    aligned_prior_bchw: torch.Tensor,
    hybrid_diff_b1hw: torch.Tensor,
    top_k: int,
    roi_size: int,
    path: str,
    batch_index: int = 0,
    dpi: int = 120,
) -> Optional[str]:
    """
    Save a 2x2 figure: current / aligned prior / heatmap / current + ROI boxes.

    Args:
        current_bchw: (B, C, H, W)
        aligned_prior_bchw: (B, C, H, W)
        hybrid_diff_b1hw: (B, 1 or C, H, W)
        path: output PNG path (parent dirs created).
        batch_index: which sample in the batch to visualize.

    Returns:
        Absolute path written, or None on failure (logged to stderr only via raise — caller may wrap).
    """
    if batch_index < 0 or batch_index >= current_bchw.shape[0]:
        raise IndexError(f"batch_index {batch_index} out of range for B={current_bchw.shape[0]}")

    cur = current_bchw[batch_index : batch_index + 1]
    hybrid = hybrid_diff_b1hw[batch_index : batch_index + 1]
    _, boxes = extract_topk_rois(cur, hybrid, top_k, roi_size, return_boxes=True)
    boxes_np = boxes[0].cpu().numpy()

    gray_cur = _batch_plane_gray(current_bchw, batch_index).numpy()
    gray_pri = _batch_plane_gray(aligned_prior_bchw, batch_index).numpy()
    hm = hybrid[0]
    if hm.shape[0] != 1:
        hm = hm.mean(dim=0, keepdim=True)
    hm = hm[0].detach().float().cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].imshow(gray_cur, cmap="gray")
    axes[0, 0].set_title("Current")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(gray_pri, cmap="gray")
    axes[0, 1].set_title("Aligned prior")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(hm, cmap="hot")
    axes[1, 0].set_title("Hybrid diff map")
    axes[1, 0].axis("off")

    axb = axes[1, 1]
    axb.imshow(gray_cur, cmap="gray")
    H, W = gray_cur.shape
    for k in range(boxes_np.shape[0]):
        x1, y1, x2, y2 = boxes_np[k]
        rw = max(0.0, float(x2 - x1))
        rh = max(0.0, float(y2 - y1))
        rect = patches.Rectangle(
            (float(x1), float(y1)),
            rw,
            rh,
            linewidth=1.5,
            edgecolor="cyan",
            facecolor="none",
        )
        axb.add_patch(rect)
    axb.set_title(f"Top-{top_k} ROIs (xyxy)")
    axb.set_xlim(0, W)
    axb.set_ylim(H, 0)
    axb.axis("off")

    plt.tight_layout()
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
