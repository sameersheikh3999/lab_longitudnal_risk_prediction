"""Smoke test: MultiViewLongitudinalDataset + MultiViewBilateralRiskModel forward/loss."""
import argparse
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src.dataloaders.risk_prediction.dataset_multiview_embed import (  # noqa: E402
    MultiViewLongitudinalDataset,
    collate_multiview_exam,
)
from src.models.MammoRegNet import MammoRegNet  # noqa: E402
from src.models.multiview_bilateral_risk import MultiViewBilateralRiskModel  # noqa: E402
from src.train.train_risk_prediction import _multiview_batch_to_device  # noqa: E402
from src.utils.utils import get_risk_loss_BCE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="combined_cases_with_followup.csv")
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--reg_ckpt", type=str, required=True)
    ap.add_argument("--mode", type=str, default="train")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = MultiViewLongitudinalDataset(args.csv, args.data_root, args.mode, deterministic_pairs=True)
    print(f"Dataset len={len(ds)}")
    batch = collate_multiview_exam([ds[0], ds[min(1, len(ds) - 1)]])
    print("time_gap", batch["time_gap"].shape)

    reg = MammoRegNet().to(dev).eval()
    reg.load_state_dict(torch.load(args.reg_ckpt, map_location=dev, weights_only=False))
    for p in reg.parameters():
        p.requires_grad = False

    model = MultiViewBilateralRiskModel(
        registration_model=reg,
        use_bilateral_asymmetry=True,
        use_density=True,
    ).to(dev)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_reg = sum(p.numel() for p in reg.parameters())
    print(f"trainable={n_trainable} | frozen_reg={n_reg}")

    mv = _multiview_batch_to_device(batch, dev)
    tg = batch["time_gap"].to(dev)
    out = model(mv, tg)
    pred = out["risk_prediction"]["pred_fused"]
    print("pred_fused", pred.shape)
    loss = get_risk_loss_BCE(pred.float(), batch["target"], batch["y_mask"])
    print("bce_loss", float(loss))
    loss.backward()
    print("backward ok")


if __name__ == "__main__":
    main()
