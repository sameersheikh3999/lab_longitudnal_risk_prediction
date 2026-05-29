"""
Export exam-level cumulative risk probabilities (years 1–5) on the EMBED test split
for ImgAlign multi-view risk models (ablation 3+).

Uses frozen MammoRegNet + MultiViewBilateralRiskModel; config.json in --path_out_dir
defines ROI / bilateral / density flags.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from src.dataloaders.risk_prediction.dataset_multiview_embed import (  # noqa: E402
    MultiViewLongitudinalDataset,
    collate_multiview_exam,
)
from src.models.MammoRegNet import MammoRegNet  # noqa: E402
from src.risk.risk_ablation_config import RiskAblationConfig  # noqa: E402
from src.risk.risk_forward import forward_risk_model  # noqa: E402
from src.risk.risk_model_factory import build_imgalign_risk_model  # noqa: E402


def _pred_years_1_to_5(pred_fused: torch.Tensor) -> torch.Tensor:
    if pred_fused.shape[1] < 5:
        raise ValueError(f"pred_fused needs at least 5 horizons, got {tuple(pred_fused.shape)}")
    return pred_fused[:, :5].float()


def _free_gpu():
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_file", type=str, default="combined_cases_with_followup.csv")
    ap.add_argument("--data_root", type=str, default="data_root")
    ap.add_argument("--path_out_dir", type=str, required=True, help="Run dir with config.json")
    ap.add_argument("--weights_path", type=str, required=True)
    ap.add_argument("--path_registration_ckpt", type=str, required=True)
    ap.add_argument(
        "--out_csv",
        type=str,
        default="",
        help="Default: <path_out_dir>/test_eval/test_probs_y1_y5.csv",
    )
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--prefetch_factor", type=int, default=4)
    ap.add_argument("--no_cuda_benchmark", action="store_true")
    args = ap.parse_args()

    out_csv = (args.out_csv or "").strip()
    if not out_csv:
        out_csv = os.path.join(args.path_out_dir, "test_eval", "test_probs_y1_y5.csv")

    class _Args:
        use_roi_branch = "False"
        use_multiview = True
        use_bilateral_asymmetry = False
        use_density = False
        use_img_alignment = "True"
        risk_model_type = "classic"
        dataset = "EMBED"
        multiview_ablation = ""

    ablation_cfg = RiskAblationConfig.load_json_if_present(args.path_out_dir, _Args())
    print(f"[INFO] Ablation: {ablation_cfg.experiment_label} ({ablation_cfg.experiment_slug})")

    _free_gpu()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"[INFO] CUDA: {torch.cuda.get_device_name(0)}")
        if not args.no_cuda_benchmark:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

    test_ds = MultiViewLongitudinalDataset(
        args.csv_file,
        args.data_root,
        "test",
        transforms=None,
        deterministic_pairs=True,
    )
    loader_kw = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device == "cuda",
        "collate_fn": collate_multiview_exam,
    }
    if args.num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(test_ds, **loader_kw)
    print(f"[INFO] Test exams: {len(test_ds)} | batch_size={args.batch_size}")

    model_reg = MammoRegNet().to(device).eval()
    try:
        reg_sd = torch.load(args.path_registration_ckpt, map_location=device, weights_only=False)
    except TypeError:
        reg_sd = torch.load(args.path_registration_ckpt, map_location=device)
    model_reg.load_state_dict(reg_sd)

    model_risk, backend = build_imgalign_risk_model(ablation_cfg, model_reg, num_years=5)
    try:
        sd = torch.load(args.weights_path, map_location=device, weights_only=False)
    except TypeError:
        sd = torch.load(args.weights_path, map_location=device)
    try:
        model_risk.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        print(f"[WARN] strict load failed ({e}); retrying strict=False")
        model_risk.load_state_dict(sd, strict=False)
    model_risk.to(device).eval()

    nb = device == "cuda"
    rows_out: list[dict] = []

    with torch.inference_mode():
        for batch in loader:
            time_gap = batch["time_gap"].to(device, non_blocking=nb)
            outputs = forward_risk_model(
                model_risk, backend, batch, time_gap, device, non_blocking=nb
            )
            probs = _pred_years_1_to_5(outputs["risk_prediction"]["pred_fused"]).cpu()
            tgt = batch["target"].float().cpu()
            n = probs.shape[0]

            for i in range(n):
                labels = tgt[i]
                rows_out.append(
                    {
                        "patient_id": batch["patient_id"][i],
                        "exam_id": batch["exam_id"][i],
                        "study_date": batch["study_date_anon"][i],
                        "density": batch["density"][i],
                        "time_gap_years": float(batch["time_gap"][i].item()),
                        "event_observed": int(batch["event_observed"][i].item()),
                        "event_time_index": int(batch["event_times"][i].item()),
                        "cancer_label_y1": int(labels[0].item()),
                        "cancer_label_y2": int(labels[1].item()),
                        "cancer_label_y3": int(labels[2].item()),
                        "cancer_label_y4": int(labels[3].item()),
                        "cancer_label_y5": int(labels[4].item()),
                        "risk_prob_y1": float(probs[i, 0].item()),
                        "risk_prob_y2": float(probs[i, 1].item()),
                        "risk_prob_y3": float(probs[i, 2].item()),
                        "risk_prob_y4": float(probs[i, 3].item()),
                        "risk_prob_y5": float(probs[i, 4].item()),
                    }
                )

    fieldnames = [
        "patient_id",
        "exam_id",
        "study_date",
        "density",
        "time_gap_years",
        "event_observed",
        "event_time_index",
        "cancer_label_y1",
        "cancer_label_y2",
        "cancer_label_y3",
        "cancer_label_y4",
        "cancer_label_y5",
        "risk_prob_y1",
        "risk_prob_y2",
        "risk_prob_y3",
        "risk_prob_y4",
        "risk_prob_y5",
    ]
    od = os.path.dirname(out_csv)
    if od:
        os.makedirs(od, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print(f"[OK] Wrote {len(rows_out)} exam rows to {out_csv}")
    _free_gpu()


if __name__ == "__main__":
    main()
