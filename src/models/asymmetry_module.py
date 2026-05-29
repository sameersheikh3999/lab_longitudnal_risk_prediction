"""
Bilateral asymmetry from pooled global features (optional contralateral breast view).

If contralateral features are missing, returns zeros and mask=0 per sample.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def bilateral_asymmetry_features(
    encoder: torch.nn.Module,
    img_current: torch.Tensor,
    img_contralateral: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
        encoder: maps (B,3,H,W) -> (B,C,H',W')
        img_current: (B, C, H, W)
        img_contralateral: (B, C, H, W) same shape or None (zeros used).
        valid_mask: (B,) float/bool 1 if paired CC/MLO contralateral exists.

    Returns:
        f_asym: (B, D) absolute difference of global pooled features.
        mask: (B, 1) float copy of valid_mask for downstream gating.
    """
    target_dtype = img_current.dtype
    x = img_current
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)

    f_cur = encoder(x)
    gp_cur = F.adaptive_avg_pool2d(f_cur, 1).flatten(1)

    B, D = gp_cur.shape
    device = gp_cur.device

    if img_contralateral is None:
        return torch.zeros(B, D, device=device, dtype=gp_cur.dtype), torch.zeros(B, 1, device=device, dtype=gp_cur.dtype)

    xc = img_contralateral
    if xc.shape[1] == 1:
        xc = xc.repeat(1, 3, 1, 1)
    f_contra = encoder(xc)
    gp_contra = F.adaptive_avg_pool2d(f_contra, 1).flatten(1)

    asym = (gp_cur - gp_contra).abs()

    if valid_mask is None:
        m = torch.ones(B, 1, device=device, dtype=asym.dtype)
    else:
        m = valid_mask.to(device=device, dtype=asym.dtype).view(B, 1).clamp(0.0, 1.0)

    return asym * m, m
