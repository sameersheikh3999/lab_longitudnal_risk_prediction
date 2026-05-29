import argparse
import csv
import json
import os
import random
from datetime import datetime, timezone

import torch
from torch.utils.data import DataLoader

from src.dataloaders.risk_prediction.dataset_csaw import BreastCancerRiskDatasetCSAWCC
from src.dataloaders.risk_prediction.dataset_embed import BreastCancerRiskDataset
from src.dataloaders.risk_prediction.dataset_multiview_embed import (
    MultiViewLongitudinalDataset,
    collate_multiview_exam,
)
from src.risk.risk_ablation_config import RiskAblationConfig
from src.evaluate.test_risk_prediction import (
    test_img_alignment_risk_pred_combined_train,
    test_jointly_feat_alignment_risk,
)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Test script for breast cancer risk prediction.")

    # Paths and setup
    parser.add_argument("--csv_file", type=str, required=True, help="Path to CSV file with data info.")
    parser.add_argument("--data_root", type=str, required=True, help="Path to data root.")
    parser.add_argument("--path_out_dir", type=str, required=True, help="Directory for saved models.")
    parser.add_argument("--path_test_folder", type=str, required=True, help="Output folder for test results.")
    parser.add_argument(
        "--weights_path",
        type=str,
        default="",
        help="If set, load this .pth directly instead of path_out_dir/best_model_risk_prediction_id-<id>.pth.",
    )

    # Training ID and epochs
    parser.add_argument("--id_training", type=int, required=True, help="ID of training run.")
    parser.add_argument("--num_epoch", type=int, required=True, help="Number of epochs (used to decide model path).")

    # Dataset
    parser.add_argument("--dataset", type=str, choices=["CSAW", "EMBED"], required=True, help="Dataset to use.")

    # Model config flags
    parser.add_argument("--use_img_alignment", type=str, help="Use image alignment model.")
    parser.add_argument("--use_img_feat_alignment_way1", type=str, help="Use image alignment deformationfield in feature space model.")
    parser.add_argument("--no_feat_alignment", type=str, help="Flag or path for no-feature-alignment model.")
    parser.add_argument("--early_stop", type=str, help="Use early stopping model instead of best or last.")
    parser.add_argument(
        "--path_registration_ckpt",
        type=str,
        default="",
        help="Path to MammoRegNet weights; required for image-alignment risk models on local machines.",
    )
    parser.add_argument(
        "--metrics_csv_path",
        type=str,
        default="",
        help="If set, append one flattened summary row of test metrics to this CSV.",
    )
    parser.add_argument("--use_roi_branch", type=str, default="False", help="Must match the trained risk model.")
    parser.add_argument("--roi_topk", type=int, default=3, help="Must match training if use_roi_branch True.")
    parser.add_argument("--roi_patch_size", type=int, default=64, help="Must match training if use_roi_branch True.")
    parser.add_argument("--roi_from_feature", type=str, default="False", help="Must match training.")
    parser.add_argument(
        "--diff_map_normalize",
        type=str,
        default="zscore",
        choices=["zscore", "minmax", "none"],
    )
    parser.add_argument(
        "--roi_aggregation", type=str, default="attention", choices=["mean", "attention"]
    )
    parser.add_argument("--roi_fused_mlp", type=str, default="True", help="Must match training.")
    parser.add_argument(
        "--roi_importance_mode",
        type=str,
        default="diff_abs_mean",
        choices=["diff_abs_mean", "diff_sq_mean", "diff_times_structure"],
    )
    parser.add_argument("--roi_pair_encoding", type=str, default="mean", choices=["mean", "delta_cat"])
    parser.add_argument("--roi_time_conditioning", type=str, default="False")

    parser.add_argument(
        "--risk_model_type",
        type=str,
        default="classic",
        choices=[
            "classic",
            "baseline_alignment",
            "alignment_roi",
            "alignment_roi_asymmetry",
            "alignment_roi_asymmetry_timedecay",
        ],
        help="Must match training checkpoint (use AGGL types for thesis runs).",
    )
    parser.add_argument("--aggl_roi_top_k", type=int, default=4)
    parser.add_argument("--aggl_roi_size", type=int, default=224)
    parser.add_argument("--aggl_lambda_pixel", type=float, default=1.0)
    parser.add_argument("--aggl_lambda_feature", type=float, default=0.0)
    parser.add_argument("--aggl_time_decay_gamma", type=float, default=0.5)
    parser.add_argument("--aggl_local_encoder_type", type=str, default="resnet18", choices=["resnet18"])
    parser.add_argument("--aggl_roi_pooling", type=str, default="attention", choices=["mean", "attention"])
    parser.add_argument("--risk_use_roi", type=str, default="auto", choices=["auto", "True", "False"])
    parser.add_argument("--risk_use_asymmetry", type=str, default="auto", choices=["auto", "True", "False"])
    parser.add_argument("--risk_use_timedecay", type=str, default="auto", choices=["auto", "True", "False"])
    parser.add_argument(
        "--return_contralateral_asymmetry",
        type=str,
        default="auto",
        choices=["auto", "True", "False"],
        help="EMBED only: load contralateral for asymmetry (auto on for asymmetry model types).",
    )
    parser.add_argument(
        "--use_multiview",
        action="store_true",
        help="Exam-level 4-view test dataset (must match training).",
    )
    parser.add_argument(
        "--use_bilateral_asymmetry",
        action="store_true",
        help="Bilateral |L-R| fusion (requires --use_multiview).",
    )
    parser.add_argument(
        "--use_multiview_bilateral",
        action="store_true",
        help="Deprecated alias for --use_multiview with default bilateral on.",
    )
    parser.add_argument("--use_density", action="store_true")
    parser.add_argument(
        "--no_bilateral_asymmetry",
        action="store_true",
        help="Multi-view ablation: lateral fusion only.",
    )
    parser.add_argument(
        "--mammoregnet_checkpoint",
        type=str,
        default="",
        help="Alias for --path_registration_ckpt.",
    )
    parser.add_argument(
        "--multiview_ablation",
        type=str,
        default="",
        choices=["", "fusion", "bilateral", "density"],
    )

    # Loader settings
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--schuffle", default=False, type=bool)
    parser.add_argument("--pin_memory", default=True, type=bool)
    parser.add_argument("--seed", default=2023, type=int)
    parser.add_argument(
        "--no_deformation_plots",
        action="store_true",
        help="Skip per-image deformation-field figures (much faster on large test sets).",
    )
    parser.add_argument(
        "--no_cuda_benchmark",
        action="store_true",
        help="Disable cudnn.benchmark (slower on fixed-size inference, use for strict reproducibility).",
    )
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=4,
        help="DataLoader prefetch batches per worker when num_workers>0.",
    )

    return parser.parse_args()


def _write_test_metrics_csv(csv_path, row):
    d = os.path.dirname(csv_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fieldnames = list(row.keys())
    new_file = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerow(row)


def _flatten_test_results(results, id_training, dataset, path_model, path_reg):
    """Build a single CSV row from nested test results."""
    ci = results["C-index"]
    njd = results["NJD"]
    inf = results.get("inference") or {}
    row = {
        "id_training": id_training,
        "dataset": dataset,
        "path_model": path_model,
        "path_registration_ckpt": path_reg,
        "risk_model_type": results.get("risk_model_type", ""),
        "mean_forward_seconds_per_batch": inf.get("mean_forward_seconds_per_batch", ""),
        "peak_gpu_memory_mb": inf.get("peak_gpu_memory_mb", ""),
        "c_index_mean": ci["Mean"],
        "c_index_ci_lower": ci["95% CI"][0],
        "c_index_ci_upper": ci["95% CI"][1],
        "njd_mean": njd["Mean"],
        "njd_ci_lower": njd["95% CI"][0],
        "njd_ci_upper": njd["95% CI"][1],
    }
    for yk, yv in results["Yearly AUCs"].items():
        key = yk.replace(" ", "_").lower()
        row[f"{key}_mean"] = yv["Mean"]
        row[f"{key}_ci_lower"] = yv["95% CI"][0]
        row[f"{key}_ci_upper"] = yv["95% CI"][1]
    row["results_json"] = json.dumps(results, default=str)
    return row


def main():
    args = parse_arguments()

    reg_ckpt = (args.mammoregnet_checkpoint or args.path_registration_ckpt or "").strip()
    if reg_ckpt and not (args.path_registration_ckpt or "").strip():
        args.path_registration_ckpt = reg_ckpt

    try:
        ablation_cfg = RiskAblationConfig.load_json_if_present(args.path_out_dir, args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"[INFO] Ablation config loaded (slug={ablation_cfg.experiment_slug})")

    # Reproducibility
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        if not args.no_cuda_benchmark:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

    print("Creating test dataset...")
    if args.dataset == "CSAW":
        test_dataset = BreastCancerRiskDatasetCSAWCC(args.csv_file, args.data_root, "test", transforms=None)
        collate_fn = None
    elif ablation_cfg.use_multiview:
        test_dataset = MultiViewLongitudinalDataset(
            args.csv_file,
            args.data_root,
            "test",
            transforms=None,
            deterministic_pairs=True,
        )
        collate_fn = collate_multiview_exam
        print(f"Multi-view test exams: {len(test_dataset)}")
    else:
        want_ct = False
        if args.return_contralateral_asymmetry == "auto":
            want_ct = args.risk_model_type in (
                "alignment_roi_asymmetry",
                "alignment_roi_asymmetry_timedecay",
            )
        else:
            want_ct = args.return_contralateral_asymmetry == "True"
        test_dataset = BreastCancerRiskDataset(
            args.csv_file,
            args.data_root,
            "test",
            transforms=None,
            return_contralateral_asymmetry=want_ct,
        )
        collate_fn = None

    loader_kw = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "shuffle": getattr(args, "shuffle", False),
        "pin_memory": args.pin_memory and dev == "cuda",
        "collate_fn": collate_fn,
    }
    if args.num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = args.prefetch_factor
    test_loader = DataLoader(test_dataset, **loader_kw)

    # Determine model path
    if (args.weights_path or "").strip():
        path_model = (args.weights_path or "").strip()
    elif args.early_stop == "True":
        model_filename = f"early_stopping_risk_prediction_id-{args.id_training}.pth"
        path_model = os.path.join(args.path_out_dir, model_filename)
    elif args.num_epoch == 99:
        model_filename = f"model_risk_prediction_training_id_{args.id_training}_last_epoch.pth"
        path_model = os.path.join(args.path_out_dir, model_filename)
    else:
        model_filename = f"best_model_risk_prediction_id-{args.id_training}.pth"
        path_model = os.path.join(args.path_out_dir, model_filename)
    path_logger = os.path.join(args.path_test_folder, f"test_risk_prediction_training_id_{args.id_training}.log")

    print(f"Model path: {path_model}")
    print(f"Logger path: {path_logger}")

    if args.use_img_alignment == "True" and not reg_ckpt:
        raise SystemExit(
            "For image-alignment risk testing, provide --path_registration_ckpt or "
            "--mammoregnet_checkpoint."
        )

    if args.use_img_alignment == "True":
        results = test_img_alignment_risk_pred_combined_train(
            test_loader,
            dev,
            path_model,
            args.path_test_folder,
            path_logger,
            args.use_img_feat_alignment_way1,
            args.dataset,
            path_registration_ckpt=reg_ckpt,
            use_roi_branch=args.use_roi_branch,
            roi_topk=args.roi_topk,
            roi_patch_size=args.roi_patch_size,
            roi_from_feature=args.roi_from_feature,
            diff_map_normalize=args.diff_map_normalize,
            roi_aggregation=args.roi_aggregation,
            roi_fused_mlp=args.roi_fused_mlp,
            roi_importance_mode=args.roi_importance_mode,
            roi_pair_encoding=args.roi_pair_encoding,
            roi_time_conditioning=args.roi_time_conditioning,
            risk_model_type=args.risk_model_type,
            aggl_roi_top_k=args.aggl_roi_top_k,
            aggl_roi_size=args.aggl_roi_size,
            aggl_lambda_pixel=args.aggl_lambda_pixel,
            aggl_lambda_feature=args.aggl_lambda_feature,
            aggl_time_decay_gamma=args.aggl_time_decay_gamma,
            aggl_local_encoder_type=args.aggl_local_encoder_type,
            aggl_roi_pooling=args.aggl_roi_pooling,
            aggl_use_roi=args.risk_use_roi,
            aggl_use_asymmetry=args.risk_use_asymmetry,
            aggl_use_timedecay=args.risk_use_timedecay,
            save_deformation_plots=not args.no_deformation_plots,
            ablation_cfg=ablation_cfg,
        )
    else:
        results = test_jointly_feat_alignment_risk(
            test_loader,
            dev,
            path_model,
            args.path_test_folder,
            path_logger,
            args.no_feat_alignment,
        )

    os.makedirs(args.path_test_folder, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = os.path.join(
        args.path_test_folder,
        f"risk_eval_{args.risk_model_type}_{ts}.json",
    )
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(results, jf, indent=2, default=str)
    print(f"[INFO] Wrote evaluation JSON to {json_path}")

    metrics_csv = (args.metrics_csv_path or "").strip()
    if metrics_csv:
        row = _flatten_test_results(results, args.id_training, args.dataset, path_model, reg_ckpt or "")
        _write_test_metrics_csv(metrics_csv, row)
        print(f"[INFO] Wrote test metrics row to {metrics_csv}")


if __name__ == "__main__":
    main()
