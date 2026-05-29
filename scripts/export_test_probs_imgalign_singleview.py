"""
Export per-image-pair cumulative risk probabilities (years 1–5) on EMBED test split
for single-view ImgAlign risk models (e.g. ablation 2: ImgAlign + ROI).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import torch
from torch.utils.data import DataLoader

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from src.dataloaders.risk_prediction.dataset_embed import BreastCancerRiskDataset  # noqa: E402
from src.models.MammoRegNet import MammoRegNet  # noqa: E402
from src.risk.risk_ablation_config import RiskAblationConfig  # noqa: E402
from src.risk.risk_forward import forward_risk_model  # noqa: E402
from src.risk.risk_model_factory import build_imgalign_risk_model  # noqa: E402


def _parse_filename(fn: str) -> tuple[str, str, str, str]:
    base = os.path.basename(fn)
    m = re.match(r"^(\d+)_([LR])_([A-Za-z]+)_(\d{4}-\d{2}-\d{2})_", base, re.I)
    if not m:
        raise ValueError(f"Unexpected filename pattern: {fn!r}")
    return m.group(1), m.group(2).upper(), m.group(3), m.group(4)


def _pred_years_1_to_5(pred_fused: torch.Tensor) -> torch.Tensor:
    if pred_fused.shape[1] < 5:
        raise ValueError(f"pred_fused needs at least 5 horizons, got {tuple(pred_fused.shape)}")
    return pred_fused[:, :5].float()


def _free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_file", type=str, default="combined_cases_with_followup.csv")
    ap.add_argument("--data_root", type=str, default="data_root")
    ap.add_argument("--path_out_dir", type=str, required=True, help="Run dir with config.json")
    ap.add_argument("--weights_path", type=str, required=True)
    ap.add_argument("--path_registration_ckpt", type=str, required=True)
    ap.add_argument("--out_csv", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--prefetch_factor", type=int, default=4)
    ap.add_argument("--no_cuda_benchmark", action="store_true")
    args = ap.parse_args()

    out_csv = (args.out_csv or "").strip()
    if not out_csv:
        out_csv = os.path.join(args.path_out_dir, "test_eval", "test_probs_y1_y5.csv")

    class _Args:
        use_roi_branch = "True"
        use_multiview = False
        use_bilateral_asymmetry = False
        use_density = False
        use_img_alignment = "True"
        risk_model_type = "classic"
        dataset = "EMBED"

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

    test_ds = BreastCancerRiskDataset(args.csv_file, args.data_root, "test", transforms=None)
    loader_kw = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device == "cuda",
    }
    if args.num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(test_ds, **loader_kw)
    print(f"[INFO] Test pairs: {len(test_ds)} | batch_size={args.batch_size}")

    model_reg = MammoRegNet().to(device).eval()
    try:
        reg_sd = torch.load(args.path_registration_ckpt, map_location=device, weights_only=False)
    except TypeError:
        reg_sd = torch.load(args.path_registration_ckpt, map_location=device)
    model_reg.load_state_dict(reg_sd)

    roi_kwargs = dict(
        use_roi_branch=ablation_cfg.use_roi_branch,
        roi_topk=3,
        roi_patch_size=64,
        roi_from_feature=False,
        diff_map_normalize="zscore",
        roi_aggregation="attention",
        roi_fused_mlp=True,
        roi_importance_mode="diff_abs_mean",
        roi_pair_encoding="mean",
        roi_time_conditioning=False,
    )
    model_risk, backend = build_imgalign_risk_model(
        ablation_cfg, model_reg, num_years=5, roi_kwargs=roi_kwargs
    )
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
            cur_ids = batch["current_image_id"]
            if isinstance(cur_ids, str):
                cur_ids = [cur_ids]

            for i in range(n):
                labels = tgt[i]
                patient_id, lat, view, study_date = _parse_filename(cur_ids[i])
                rows_out.append(
                    {
                        "patient_id": patient_id,
                        "laterality": lat,
                        "view": view,
                        "study_date": study_date,
                        "time_gap_years": float(batch["time_gap"][i].item()),
                        "event_observed": int(batch["event_observed"][i].item()),
                        "event_time_index": int(batch["event_times"][i].item()),
                        "density": batch["density"][i] if isinstance(batch["density"], list) else batch["density"],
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
        "laterality",
        "view",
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

    print(f"[OK] Wrote {len(rows_out)} rows to {out_csv}")
    _free_gpu()


if __name__ == "__main__":
    main()
