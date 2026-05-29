"""Unified forward pass for ImgAlign risk models (single-view vs multi-view)."""

from __future__ import annotations

import torch

from src.dataloaders.risk_prediction.dataset_multiview_embed import VIEW_KEYS


def multiview_batch_to_device(batch, device, non_blocking=False):
    """Move collated exam batch to device; view tensors are [B, 1, H, W]."""
    out = {}
    for vk in VIEW_KEYS:
        out[vk] = {
            "current": batch[vk]["current"].to(
                device, dtype=torch.float32, non_blocking=non_blocking
            ),
            "prior": batch[vk]["prior"].to(
                device, dtype=torch.float32, non_blocking=non_blocking
            ),
            "mask": batch[vk]["mask"].to(device, non_blocking=non_blocking),
        }
    out["density_idx"] = batch["density_idx"].to(device, non_blocking=non_blocking)
    return out


def aggl_forward_kw(batch, device, nb):
    """Optional kwargs for AlignmentGuidedGlobalLocalRiskNet."""
    kw = {}
    if batch.get("contralateral_image") is not None:
        kw["contralateral_current"] = batch["contralateral_image"].to(
            device, dtype=torch.float32, non_blocking=nb
        )
    if batch.get("asymmetry_valid") is not None:
        kw["asymmetry_valid"] = batch["asymmetry_valid"].to(
            device, dtype=torch.float32, non_blocking=nb
        )
    if batch.get("multi_prior_images") is not None:
        kw["multi_prior_images"] = batch["multi_prior_images"].to(
            device, dtype=torch.float32, non_blocking=nb
        )
    if batch.get("multi_prior_delta_years") is not None:
        kw["multi_prior_delta_years"] = batch["multi_prior_delta_years"].to(
            device, dtype=torch.float32, non_blocking=nb
        )
    return kw


def forward_risk_model(
    model,
    backend: str,
    batch,
    time_gap,
    device,
    non_blocking: bool = False,
    aggl_forward: bool = False,
):
    """
    Returns model outputs dict (must include 'risk_prediction').

    backend: 'multiview' | 'single_view' | 'aggl'
    """
    if backend == "multiview":
        mv_batch = multiview_batch_to_device(batch, device, non_blocking)
        return model(mv_batch, time_gap)

    current_image = batch["current_image"].to(
        device, dtype=torch.float32, non_blocking=non_blocking
    )
    prior_image = batch["previous_image"].to(
        device, dtype=torch.float32, non_blocking=non_blocking
    )
    fwd_kw = aggl_forward_kw(batch, device, non_blocking) if aggl_forward else {}
    return model(current_image, prior_image, time_gap, **fwd_kw)
