"""
Export years 1–5 risk probabilities for a fixed patient ID list (multi-view ablation).
Scans train / val / test under data_root and writes one CSV with cohort label per patient.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset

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

POSITIVE_PATIENT_IDS = [
    10119504, 10173804, 10425807, 10587114, 10975353,
    11354401, 11513410, 11579484, 11788704, 11910217,
    12057341, 12249159, 12299901, 12461628, 12753852,
]

NEGATIVE_PATIENT_IDS = [
    10093833, 10138685, 10141610, 10143862, 10193734,
    10283168, 10403980, 10412436, 10495843, 10504842,
    10513594, 10621490, 10629774, 10640041, 10789738,
]


def _pred_years_1_to_5(pred_fused: torch.Tensor) -> torch.Tensor:
    return pred_fused[:, :5].float()


def _cohort_map() -> dict[str, str]:
    m = {str(p): "positive" for p in POSITIVE_PATIENT_IDS}
    m.update({str(p): "negative" for p in NEGATIVE_PATIENT_IDS})
    return m


def _indices_for_patients(dataset: MultiViewLongitudinalDataset, patient_ids: set[str]) -> list[int]:
    out = []
    for i, meta in enumerate(dataset.samples):
        pid = str(meta["patient_id"])
        if pid in patient_ids:
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_file", type=str, default="combined_cases_with_followup.csv")
    ap.add_argument("--data_root", type=str, default="data_root")
    ap.add_argument("--path_out_dir", type=str, default="runs/risk_ablation_3_imgalign_multiview")
    ap.add_argument(
        "--weights_path",
        type=str,
        default="runs/risk_ablation_3_imgalign_multiview/best_imgalign_multiview_id-603.pth",
    )
    ap.add_argument(
        "--path_registration_ckpt",
        type=str,
        default="runs/mammoreg_embed_align_from_scratch/best_model_registration_id_101.pth",
    )
    ap.add_argument(
        "--out_csv",
        type=str,
        default="runs/risk_ablation_3_imgalign_multiview/test_eval/patient_subset_probs_y1_y5.csv",
    )
    ap.add_argument("--batch_size", type=int, default=6)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--prefetch_factor", type=int, default=4)
    ap.add_argument(
        "--splits",
        type=str,
        default="test,val,train",
        help="Comma-separated modes to search for longitudinal exam pairs.",
    )
    args = ap.parse_args()

    cohort = _cohort_map()
    patient_ids = set(cohort.keys())

    # CSV metadata: Label, Time_to_Cancer per exam
    df = pd.read_csv(args.csv_file, low_memory=False)
    df["patient_id"] = df["patient_id"].astype(str)
    df["exam_id"] = df["exam_id"].astype(str)
    exam_meta: dict[tuple[str, str], dict] = {}
    for _, row in df[df["patient_id"].isin(patient_ids)].iterrows():
        key = (str(row["patient_id"]), str(row["exam_id"]))
        if key not in exam_meta:
            exam_meta[key] = {
                "csv_label": row.get("Label", ""),
                "time_to_cancer_years": row.get("Time_to_Cancer_Years", ""),
            }

    class _Args:
        use_roi_branch = "False"
        use_multiview = True
        use_bilateral_asymmetry = False
        use_density = False
        use_img_alignment = "True"
        risk_model_type = "classic"
        dataset = "EMBED"

    ablation_cfg = RiskAblationConfig.load_json_if_present(args.path_out_dir, _Args())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"[INFO] CUDA: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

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
    except RuntimeError:
        model_risk.load_state_dict(sd, strict=False)
    model_risk.to(device).eval()

    nb = device == "cuda"
    rows_out: list[dict] = []
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    for mode in splits:
        ds = MultiViewLongitudinalDataset(
            args.csv_file,
            args.data_root,
            mode,
            transforms=None,
            deterministic_pairs=True,
        )
        idxs = _indices_for_patients(ds, patient_ids)
        if not idxs:
            print(f"[INFO] split={mode}: 0 exam pairs for target patients")
            continue
        print(f"[INFO] split={mode}: {len(idxs)} exam pairs for target patients")
        sub = Subset(ds, idxs)
        loader_kw = {
            "batch_size": args.batch_size,
            "shuffle": False,
            "num_workers": args.num_workers,
            "pin_memory": nb,
            "collate_fn": collate_multiview_exam,
        }
        if args.num_workers > 0:
            loader_kw["persistent_workers"] = True
            loader_kw["prefetch_factor"] = args.prefetch_factor
        loader = DataLoader(sub, **loader_kw)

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
                    pid = str(batch["patient_id"][i])
                    eid = str(batch["exam_id"][i])
                    em = exam_meta.get((pid, eid), {})
                    labels = tgt[i]
                    rows_out.append(
                        {
                            "cohort": cohort.get(pid, "unknown"),
                            "patient_id": pid,
                            "exam_id": eid,
                            "study_date": batch["study_date_anon"][i],
                            "data_split": mode,
                            "csv_label": em.get("csv_label", ""),
                            "time_to_cancer_years_csv": em.get("time_to_cancer_years", ""),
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

    rows_out.sort(key=lambda r: (r["cohort"], r["patient_id"], r["study_date"], r["exam_id"]))

    fieldnames = [
        "cohort",
        "patient_id",
        "exam_id",
        "study_date",
        "data_split",
        "csv_label",
        "time_to_cancer_years_csv",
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
    od = os.path.dirname(args.out_csv)
    if od:
        os.makedirs(od, exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    found = {r["patient_id"] for r in rows_out}
    missing = sorted(patient_ids - found)
    print(f"[OK] Wrote {len(rows_out)} exam-pair rows to {args.out_csv}")
    if missing:
        print(f"[WARN] No longitudinal pairs found for patient_ids: {missing}")


if __name__ == "__main__":
    main()
