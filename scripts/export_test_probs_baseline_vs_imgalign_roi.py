"""
Export per-exam cumulative risk probabilities (years 1–5) for test split:
  - baseline: CombinedImgAlignmentRiskModel + MammoRegNet, **no** temporal ROI branch
    (matches `runs/baseline_risk_prediction.pth` — full ImgAlign risk+reg weights).
  - improved: CombinedImgAlignmentRiskModel + same registration + **ROI** branch
    (match training run 403).

CSV columns include demographics from combined_cases_with_followup.csv (race is included
but left blank if no such column exists in the CSV).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataloaders.risk_prediction.dataset_embed import BreastCancerRiskDataset
from src.models.MammoRegNet import MammoRegNet
from src.models.model_combined_alignment_risk import CombinedImgAlignmentRiskModel


def _parse_filename(fn: str) -> tuple[str, str, str, str]:
    """EMBED PNG: {patient_id}_{L|R}_{CC|MLO}_{YYYY-MM-DD}_*.png"""
    base = os.path.basename(fn)
    m = re.match(
        r"^(\d+)_([LR])_([A-Za-z]+)_(\d{4}-\d{2}-\d{2})_",
        base,
        re.I,
    )
    if not m:
        raise ValueError(f"Unexpected filename pattern: {fn!r}")
    return m.group(1), m.group(2).upper(), m.group(3), m.group(4)


def _build_csv_index(df: pd.DataFrame) -> dict[tuple[Any, str, str, str], dict[str, Any]]:
    """Key: (patient_id, laterality, view, study_date_anon)."""
    out: dict[tuple[Any, str, str, str], dict[str, Any]] = {}
    d = df.copy()
    d["study_date_anon"] = pd.to_datetime(d["study_date_anon"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    for _, row in d.iterrows():
        key = (
            str(row["patient_id"]),
            str(row["ImageLateralityFinal"]),
            str(row["view"]),
            str(row["study_date_anon"]),
        )
        race = row["race"] if "race" in d.columns and pd.notna(row.get("race", "")) else ""
        out[key] = {
            "exam_id": row.get("exam_id", ""),
            "race": race if race is not None else "",
        }
    return out


def _pred_years_1_to_5(pred_fused: torch.Tensor) -> torch.Tensor:
    """(B, T) with T>=5 -> (B, 5) first five cumulative probabilities."""
    if pred_fused.shape[1] < 5:
        raise ValueError(f"pred_fused needs at least 5 horizons, got shape {tuple(pred_fused.shape)}")
    return pred_fused[:, :5].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_file", type=str, default="combined_cases_with_followup.csv")
    ap.add_argument("--data_root", type=str, default="data_root")
    ap.add_argument(
        "--path_registration_ckpt",
        type=str,
        default="",
        help="Optional; both checkpoints already include MammoRegNet weights.",
    )
    ap.add_argument("--baseline_ckpt", type=str, default="runs/baseline_risk_prediction.pth")
    ap.add_argument("--improved_ckpt", type=str, default="runs/risk_img_align_embed_roi_fp32/best_model_risk_prediction_id-403.pth")
    ap.add_argument("--out_csv", type=str, default="runs/test_probs_baseline_vs_imgalign_roi_403.csv")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.chdir(repo)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.csv_file, low_memory=False)
    meta_idx = _build_csv_index(df)

    test_ds = BreastCancerRiskDataset(args.csv_file, args.data_root, "test", transforms=None)
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device == "cuda",
    )

    try:
        sd_b = torch.load(args.baseline_ckpt, map_location=device, weights_only=False)
    except TypeError:
        sd_b = torch.load(args.baseline_ckpt, map_location=device)

    # --- Baseline: ImgAlign, no ROI branch (checkpoint bundles MammoRegNet + risk) ---
    reg_base = MammoRegNet().to(device).eval()
    roi_kwargs_off = dict(
        use_roi_branch=False,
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
    model_base = CombinedImgAlignmentRiskModel(
        num_years=5, registration_model=reg_base, **roi_kwargs_off
    ).to(device).eval()
    try:
        model_base.load_state_dict(sd_b, strict=True)
    except RuntimeError as e:
        print(f"[WARN] baseline strict load failed ({e}); retrying strict=False")
        model_base.load_state_dict(sd_b, strict=False)

    # --- Improved (ImgAlign + ROI): separate registration instance + weights from improved ckpt ---
    reg_imp = MammoRegNet().to(device).eval()
    roi_kwargs_on = dict(
        use_roi_branch=True,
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
    model_imp = CombinedImgAlignmentRiskModel(
        num_years=5, registration_model=reg_imp, **roi_kwargs_on
    ).to(device).eval()
    try:
        sd_i = torch.load(args.improved_ckpt, map_location=device, weights_only=False)
    except TypeError:
        sd_i = torch.load(args.improved_ckpt, map_location=device)
    try:
        model_imp.load_state_dict(sd_i, strict=True)
    except RuntimeError as e:
        print(f"[WARN] improved strict load failed ({e}); retrying strict=False")
        model_imp.load_state_dict(sd_i, strict=False)

    rows_out: list[dict[str, Any]] = []

    with torch.inference_mode():
        for batch in loader:
            cur = batch["current_image"].to(device, dtype=torch.float32, non_blocking=True)
            pri = batch["previous_image"].to(device, dtype=torch.float32, non_blocking=True)
            tg = batch["time_gap"].to(device, non_blocking=True)
            tgt = batch["target"]
            if isinstance(tgt, torch.Tensor):
                tgt_np = tgt.float().cpu().numpy()
            else:
                tgt_np = torch.stack(list(tgt), dim=0).float().cpu().numpy()

            pb = _pred_years_1_to_5(model_base(cur, pri, tg)["risk_prediction"]["pred_fused"])
            pi = _pred_years_1_to_5(model_imp(cur, pri, tg)["risk_prediction"]["pred_fused"])

            n = cur.shape[0]
            cur_ids = batch["current_image_id"]
            if isinstance(cur_ids, str):
                cur_ids = [cur_ids]

            for i in range(n):
                fn = cur_ids[i]
                patient_id, lat, view, study_date = _parse_filename(fn)
                key = (patient_id, lat, view, study_date)
                meta = meta_idx.get(key, {})
                exam_id = meta.get("exam_id", "")
                race = meta.get("race", "")

                labels = tgt_np[i]
                if labels.shape[0] < 5:
                    raise ValueError(f"target too short: {labels.shape}")

                rows_out.append(
                    {
                        "patient_id": patient_id,
                        "exam_id": exam_id,
                        "laterality": lat,
                        "view": view,
                        "study_date": study_date,
                        "race": race,
                        "cancer_label_y1": int(labels[0]),
                        "cancer_label_y2": int(labels[1]),
                        "cancer_label_y3": int(labels[2]),
                        "cancer_label_y4": int(labels[3]),
                        "cancer_label_y5": int(labels[4]),
                        "baseline_prob_y1": float(pb[i, 0].item()),
                        "baseline_prob_y2": float(pb[i, 1].item()),
                        "baseline_prob_y3": float(pb[i, 2].item()),
                        "baseline_prob_y4": float(pb[i, 3].item()),
                        "baseline_prob_y5": float(pb[i, 4].item()),
                        "endline_prob_y1": float(pi[i, 0].item()),
                        "endline_prob_y2": float(pi[i, 1].item()),
                        "endline_prob_y3": float(pi[i, 2].item()),
                        "endline_prob_y4": float(pi[i, 3].item()),
                        "endline_prob_y5": float(pi[i, 4].item()),
                    }
                )

    fieldnames = [
        "patient_id",
        "exam_id",
        "laterality",
        "view",
        "study_date",
        "race",
        "cancer_label_y1",
        "cancer_label_y2",
        "cancer_label_y3",
        "cancer_label_y4",
        "cancer_label_y5",
        "baseline_prob_y1",
        "baseline_prob_y2",
        "baseline_prob_y3",
        "baseline_prob_y4",
        "baseline_prob_y5",
        "endline_prob_y1",
        "endline_prob_y2",
        "endline_prob_y3",
        "endline_prob_y4",
        "endline_prob_y5",
    ]
    od = os.path.dirname(args.out_csv)
    if od:
        os.makedirs(od, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    print(f"[OK] Wrote {len(rows_out)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
