"""
Dry-run: AGGL forward, loss, backward; frozen MammoRegNet; tensor shapes.

Usage (from repo root):
  python scripts/smoke_aggl_forward.py
  python scripts/smoke_aggl_forward.py --reg_ckpt path/to/mammoregnet.pth
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

# Repo root on path
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.models.MammoRegNet import MammoRegNet  # noqa: E402
from src.models.alignment_guided_global_local_risk_net import (  # noqa: E402
    AlignmentGuidedGlobalLocalRiskNet,
)
from src.utils.utils import get_risk_loss_BCE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg_ckpt", type=str, default="", help="Optional MammoRegNet weights (.pth)")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    dev = args.device
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
        print("[INFO] CUDA unavailable; using CPU.")

    B, H, W = 2, 256, 256
    cur = torch.randn(B, 1, H, W, device=dev)
    pri = torch.randn(B, 1, H, W, device=dev)
    tg = torch.tensor([1.0, 3.0], device=dev)
    target = torch.zeros(B, 6)
    target_prior = torch.zeros(B, 6)
    y_mask = torch.ones(B, 6)
    y_mask_prior = torch.ones(B, 6)
    contra = torch.randn(B, 1, H, W, device=dev)
    asym_valid = torch.tensor([1.0, 0.0], device=dev)

    reg = MammoRegNet().to(dev).eval()
    if args.reg_ckpt.strip():
        try:
            sd = torch.load(args.reg_ckpt.strip(), map_location=dev, weights_only=False)
        except TypeError:
            sd = torch.load(args.reg_ckpt.strip(), map_location=dev)
        reg.load_state_dict(sd)
        print("[INFO] Loaded MammoRegNet checkpoint:", args.reg_ckpt)

    model = AlignmentGuidedGlobalLocalRiskNet(
        registration_model=reg,
        num_years=5,
        use_roi=True,
        use_asymmetry=True,
        use_timedecay=False,
        roi_top_k=4,
        roi_size=96,
        lambda_pixel=1.0,
        lambda_feature=0.0,
    ).to(dev)

    reg_trainable = sum(p.numel() for p in reg.parameters() if p.requires_grad)
    risk_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    reg_total = sum(p.numel() for p in reg.parameters())
    print(f"model_type=alignment_roi_asymmetry (smoke) | risk_trainable_params={risk_trainable}")
    print(f"MammoRegNet requires_grad True count={reg_trainable} (expect 0) | total params={reg_total}")

    out = model(cur, pri, tg, contralateral_current=contra, asymmetry_valid=asym_valid)
    pred = out["risk_prediction"]
    fused = pred["pred_fused"]
    print(f"pred_fused shape (cumulative hazards): {tuple(fused.shape)}  # expect [B, T] with T=num_years+1")

    rois = torch.empty(0)
    if model.use_roi:
        from src.models.roi_extractor_aggl import extract_topk_rois

        cur3 = cur.repeat(1, 3, 1, 1)
        rois = extract_topk_rois(cur3, out["hybrid_diff_map"], top_k=4, roi_size=96)
        print(f"ROI tensor shape: {tuple(rois.shape)}  # [B,K,3,roi,roi] when diff-map aligns with encoder RGB repeat")

    loss = get_risk_loss_BCE(pred["pred_fused"].float(), target, y_mask)
    loss.backward()
    print(f"loss={loss.item():.6f} | backward ok")

    if dev == "cuda":
        torch.cuda.synchronize()
        mb = torch.cuda.max_memory_allocated() / (1024.0**2)
        print(f"peak_gpu_memory_mb (after one forward+backward): {mb:.2f}")

    print("smoke_aggl_forward: OK")


if __name__ == "__main__":
    main()
