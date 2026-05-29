"""
Optional time-decayed fusion of multiple aligned prior feature vectors.

Weights: w_t = softmax(-gamma * delta_years_t) (earlier / larger gap -> smaller weight if gamma>0).

Single prior: pass features (B, 1, D) and any deltas; reduces to one vector.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def fuse_prior_features_time_decay(
    prior_feats: torch.Tensor,
    delta_years: torch.Tensor,
    gamma: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Args:
        prior_feats: (B, T, D) pooled prior representations (aligned branch).
        delta_years: (B, T) non-negative time from each prior exam to current (years).
        gamma: decay strength; 0 => uniform average.

    Returns:
        (B, D) fused prior vector.
    """
    if prior_feats.dim() != 3:
        raise ValueError(f"prior_feats must be (B,T,D), got {prior_feats.shape}")
    B, T, D = prior_feats.shape
    if delta_years.shape != (B, T):
        raise ValueError(f"delta_years must be (B,T)={(B,T)}, got {delta_years.shape}")

    if T == 1:
        return prior_feats.squeeze(1)

    dy = delta_years.float().clamp_min(0.0)
    if gamma <= 0:
        return prior_feats.mean(dim=1)

    w = torch.exp(-gamma * dy)
    w = w / (w.sum(dim=1, keepdim=True) + eps)
    return (prior_feats * w.unsqueeze(-1)).sum(dim=1)
