import argparse
import os
import random
import sys

import torch
from torch.utils.data import DataLoader

from src.dataloaders.risk_prediction.dataset_csaw import BreastCancerRiskDatasetCSAWCC
from src.dataloaders.risk_prediction.dataset_embed import BreastCancerRiskDataset
from src.dataloaders.risk_prediction.dataset_multiview_embed import (
    MultiViewLongitudinalDataset,
    collate_multiview_exam,
)
from src.risk.risk_ablation_config import RiskAblationConfig
from src.risk.risk_aggl_presets import AGGL_FORWARD_TYPES
from src.train.train_risk_prediction import (
    train_val_jointly,
    train_val_jointly_img_alignment,
)



def parse_arguments():
    parser = argparse.ArgumentParser(description="Training config for breast cancer risk prediction")

    # Paths and dataset
    parser.add_argument("--csv_file", type=str, required=True, help="Path to CSV file with dataset info")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of dataset images")
    parser.add_argument("--path_out_dir", type=str, required=True, help="Output directory for saving models and logs")
    parser.add_argument("--id_training", type=int, required=True, help="Unique training run ID")
    parser.add_argument("--dataset", type=str, default="EMBED", help="Dataset to use (EMBED or CSAW)")

    # Training settings
    parser.add_argument("--augmentations", type=str, required=True, help="Enable data augmentation if 'True'")
    parser.add_argument("--use_scheduler", type=str, required=True, help="Use learning rate scheduler if 'True'")
    parser.add_argument("--use_img_alignment", type=str, default="False", help="Enable image-level alignment if 'True'")
    parser.add_argument("--use_img_feat_alignment", type=str, default="False", help="Enable image-feature alignment if 'True'")
    parser.add_argument("--no_feat_Alignment", type=str, default="False", help="Disable feature alignment if 'True'")
    parser.add_argument("--use_reg_loss", type=str, default="False", help="Use regularization loss if 'True'")
    parser.add_argument("--lambda_regu", type=float, default=0.2, help="Weight for regularization loss")

    parser.add_argument("--patience_lr_scheduler", default=5, type=int, help="Patience epochs for LR scheduler")
    parser.add_argument("--patience", default=15, type=int, help="Patience epochs for early stopping")
    parser.add_argument("--accumulation_steps", default=1, type=int, help="Gradient accumulation steps")
    parser.add_argument("--lr_decay", default=0.5, type=float, help="Learning rate decay factor")
    parser.add_argument("--learning_rate", default=1e-4, type=float, help="Initial learning rate")
    parser.add_argument("--weight_decay", default=1e-5, type=float, help="Weight decay for optimizer")
    parser.add_argument("--num_epochs", default=100, type=int, help="Number of training epochs")

    # DataLoader params (defaults tuned for RTX 4080 16GB + ImgAlign: AMP on, cudnn benchmark)
    parser.add_argument(
        "--batch_size",
        default=14,
        type=int,
        help="Per-step batch size. Default 14 fits ImgAlign+ResNet under ~16GB with AMP; use --no_amp or lower if OOM.",
    )
    parser.add_argument(
        "--num_workers",
        default=8,
        type=int,
        help="DataLoader workers. Default 8 for desktop NVMe/CPU; reduce if I/O or RAM constrained.",
    )
    parser.add_argument(
        "--prefetch_factor",
        default=4,
        type=int,
        help="Batches prefetched per worker when num_workers>0 (higher keeps GPU fed; uses RAM).",
    )
    parser.add_argument("--schuffle", default=True, type=bool, help="Shuffle training data")
    parser.add_argument("--pin_memory", default=True, type=bool, help="Use pin_memory in DataLoader")

    # Reproducibility
    parser.add_argument("--seed", default=2023, type=int, help="Random seed for reproducibility")

    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision (FP16) for image-alignment training.",
    )
    parser.add_argument(
        "--allow_cpu_img_align",
        action="store_true",
        help="Allow ImgAlign risk training on CPU (very slow). Default: require CUDA when --use_img_alignment True.",
    )
    parser.add_argument(
        "--no_cuda_benchmark",
        action="store_true",
        help="Keep cuDNN deterministic mode (slower). Default for ImgAlign+CUDA enables benchmark for speed.",
    )

    parser.add_argument(
        "--path_registration_ckpt",
        type=str,
        default="",
        help="Path to pretrained MammoRegNet state_dict (.pth). Required when --use_img_alignment True.",
    )
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")

    parser.add_argument(
        "--resume_latest",
        action="store_true",
        help="Resume ImgAlign risk training from checkpoint_risk_latest_id_<id>.pth under path_out_dir (if file exists).",
    )
    parser.add_argument(
        "--resume_checkpoint",
        type=str,
        default="",
        help="Explicit path to a full ImgAlign risk checkpoint (.pth); overrides --resume_latest.",
    )
    parser.add_argument(
        "--use_roi_branch",
        type=str,
        default="False",
        help="If True, temporal top-K difference ROIs + 4x512 fused head (use with use_img_alignment True).",
    )
    parser.add_argument("--roi_topk", type=int, default=3, help="Number of top salience cells for ROI (e.g. 3 or 5).")
    parser.add_argument(
        "--roi_patch_size",
        type=int,
        default=64,
        help="Square patch size: pixels for image ROIs; feature cells if --roi_from_feature True (e.g. 3 on 7x7 maps).",
    )
    parser.add_argument(
        "--roi_from_feature",
        type=str,
        default="False",
        help="If True, ROIs on ResNet feature maps (512ch -> 1x1 conv to 3ch) else on aligned images.",
    )
    parser.add_argument(
        "--diff_map_normalize",
        type=str,
        default="zscore",
        choices=["zscore", "minmax", "none"],
        help="Normalization for temporal-difference / salience map.",
    )
    parser.add_argument(
        "--roi_aggregation",
        type=str,
        default="attention",
        choices=["mean", "attention"],
        help="How to pool K local ROI encodings into a single vector.",
    )
    parser.add_argument(
        "--roi_fused_mlp",
        type=str,
        default="True",
        help="If True, apply 2048-d MLP reLU+dropout before the fused hazard head (ROI head only).",
    )
    parser.add_argument(
        "--roi_importance_mode",
        type=str,
        default="diff_abs_mean",
        choices=["diff_abs_mean", "diff_sq_mean", "diff_times_structure"],
        help="ROI salience map: baseline diff_abs_mean; diff_sq_mean emphasizes large changes; "
        "diff_times_structure weights by current appearance (image or feature map).",
    )
    parser.add_argument(
        "--roi_pair_encoding",
        type=str,
        default="mean",
        choices=["mean", "delta_cat"],
        help="How to fuse current vs warped patch embeddings before K pooling: mean (baseline) or "
        "delta_cat ([e_cur; e_warp-e_cur] projected to 512-d).",
    )
    parser.add_argument(
        "--roi_time_conditioning",
        type=str,
        default="False",
        help="If True, modulate pooled ROI vector by exam-interval time_gap (FiLM). ImgAlign+ROI only.",
    )
    parser.add_argument(
        "--risk_weight_fused",
        type=float,
        default=1.0,
        help="Weight for fused-head BCE loss.",
    )
    parser.add_argument(
        "--risk_weight_cur",
        type=float,
        default=0.2,
        help="Weight for current-head BCE loss.",
    )
    parser.add_argument(
        "--risk_weight_pri",
        type=float,
        default=0.2,
        help="Weight for prior-head BCE loss.",
    )
    parser.add_argument(
        "--rank_loss_weight",
        type=float,
        default=0.0,
        help="Optional pairwise ranking-loss weight added to fused risk loss (0 disables).",
    )
    parser.add_argument(
        "--rank_margin",
        type=float,
        default=0.0,
        help="Margin used by pairwise ranking loss.",
    )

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
        help="Thesis AGGL ablations vs classic ImgAlign baseline.",
    )
    parser.add_argument("--aggl_roi_top_k", type=int, default=4)
    parser.add_argument("--aggl_roi_size", type=int, default=224)
    parser.add_argument("--aggl_lambda_pixel", type=float, default=1.0)
    parser.add_argument("--aggl_lambda_feature", type=float, default=0.0)
    parser.add_argument("--aggl_time_decay_gamma", type=float, default=0.5)
    parser.add_argument(
        "--aggl_local_encoder_type",
        type=str,
        default="resnet18",
        choices=["resnet18"],
    )
    parser.add_argument(
        "--aggl_roi_pooling",
        type=str,
        default="attention",
        choices=["mean", "attention"],
    )
    parser.add_argument(
        "--risk_use_roi",
        type=str,
        default="auto",
        choices=["auto", "True", "False"],
        help="Override AGGL ROI branch (default follows --risk_model_type preset).",
    )
    parser.add_argument(
        "--risk_use_asymmetry",
        type=str,
        default="auto",
        choices=["auto", "True", "False"],
    )
    parser.add_argument(
        "--risk_use_timedecay",
        type=str,
        default="auto",
        choices=["auto", "True", "False"],
    )
    parser.add_argument(
        "--risk_use_amp",
        action="store_true",
        help="Enable AMP for AGGL image-alignment training (default off; classic path still uses --no_amp logic).",
    )
    parser.add_argument(
        "--save_roi_visualizations",
        action="store_true",
        help="Save one AGGL ROI panel (first train batch, epoch 0) under <path_out_dir>/roi_visualizations/.",
    )
    parser.add_argument(
        "--return_contralateral_asymmetry",
        type=str,
        default="auto",
        choices=["auto", "True", "False"],
        help="EMBED only: load paired contralateral view for asymmetry. Auto enables for asymmetry model types.",
    )

    # Ablation toggles (ImgAlign base; frozen MammoRegNet)
    parser.add_argument(
        "--use_multiview",
        action="store_true",
        help="Exam-level 4-view inputs (L_CC, L_MLO, R_CC, R_MLO) with prior exam pairing.",
    )
    parser.add_argument(
        "--use_bilateral_asymmetry",
        action="store_true",
        help="Fuse |f_left - f_right| after lateral multi-view fusion (requires --use_multiview).",
    )
    parser.add_argument(
        "--use_multiview_bilateral",
        action="store_true",
        help="Deprecated alias: enables --use_multiview and default bilateral asymmetry unless --no_bilateral_asymmetry.",
    )
    parser.add_argument(
        "--use_density",
        action="store_true",
        help="Fuse breast-density embedding before the risk head (multi-view path only).",
    )
    parser.add_argument(
        "--no_bilateral_asymmetry",
        action="store_true",
        help="Ablation: multi-view lateral fusion only (skip |f_left - f_right| term).",
    )
    parser.add_argument(
        "--mammoregnet_checkpoint",
        type=str,
        default="",
        help="Alias for --path_registration_ckpt (frozen MammoRegNet weights).",
    )
    parser.add_argument(
        "--multiview_ablation",
        type=str,
        default="",
        choices=["", "fusion", "bilateral", "density"],
        help=(
            "Convenience preset when --use_multiview_bilateral: "
            "fusion | bilateral | density (overrides asymmetry/density flags)."
        ),
    )

    return parser.parse_args()


def main():
    # Linux: expandable allocator reduces fragmentation on Ada-class GPUs (unsupported on Windows torch builds).
    if sys.platform != "win32":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    args = parse_arguments()

    reg_ckpt = (args.mammoregnet_checkpoint or args.path_registration_ckpt or "").strip()
    if reg_ckpt and not (args.path_registration_ckpt or "").strip():
        args.path_registration_ckpt = reg_ckpt

    try:
        ablation_cfg = RiskAblationConfig.from_training_args(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if ablation_cfg.use_multiview and args.use_img_alignment != "True":
        raise SystemExit("--use_multiview requires --use_img_alignment True.")

    if args.use_img_alignment == "True" and not reg_ckpt:
        raise SystemExit(
            "When --use_img_alignment True, set --path_registration_ckpt or "
            "--mammoregnet_checkpoint to your MammoRegNet checkpoint (.pth)."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.use_img_alignment == "True" and device == "cpu" and not args.allow_cpu_img_align:
        raise SystemExit(
            "Image-alignment risk training requires a CUDA-enabled PyTorch build and a visible GPU, "
            "but torch.cuda.is_available() is False.\n"
            f"  torch.__version__ = {torch.__version__}\n"
            "Install CUDA wheels (example for CUDA 12.4 on Windows):\n"
            "  pip uninstall -y torch torchvision\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
            "For smoke tests on CPU only, pass --allow_cpu_img_align (AMP will stay off)."
        )
    if device == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    img_cuda = args.use_img_alignment == "True" and device == "cuda"
    if img_cuda and not args.no_cuda_benchmark:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    elif args.seed is not None:
        torch.backends.cudnn.deterministic = True

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed)

    # Setup image augmentations for training if enabled
    if args.augmentations == "True":
        import kornia.augmentation as K

        transforms_img_train = torch.nn.Sequential(
            K.RandomRotation(degrees=10),
            K.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        )
        transforms_img_val = None
    else:
        transforms_img_train = None
        transforms_img_val = None

    print(f"Train augmentations: {transforms_img_train}")

    # Load datasets based on selection
    if args.dataset.upper() == "CSAW":
        train_dataset = BreastCancerRiskDatasetCSAWCC(
            args.csv_file, args.data_root, "train", transforms=transforms_img_train
        )
        validation_dataset = BreastCancerRiskDatasetCSAWCC(
            args.csv_file, args.data_root, "val", transforms=transforms_img_val
        )
    elif ablation_cfg.use_multiview:
        train_dataset = MultiViewLongitudinalDataset(
            args.csv_file,
            args.data_root,
            "train",
            transforms=transforms_img_train,
            deterministic_pairs=False,
        )
        validation_dataset = MultiViewLongitudinalDataset(
            args.csv_file,
            args.data_root,
            "val",
            transforms=transforms_img_val,
            deterministic_pairs=True,
        )
        print(
            f"Multi-view exams: train={len(train_dataset)} | val={len(validation_dataset)}"
        )
    else:
        want_ct = False
        if args.return_contralateral_asymmetry == "auto":
            want_ct = args.risk_model_type in (
                "alignment_roi_asymmetry",
                "alignment_roi_asymmetry_timedecay",
            )
        else:
            want_ct = args.return_contralateral_asymmetry == "True"
        train_dataset = BreastCancerRiskDataset(
            args.csv_file,
            args.data_root,
            "train",
            transforms=transforms_img_train,
            return_contralateral_asymmetry=want_ct,
        )
        validation_dataset = BreastCancerRiskDataset(
            args.csv_file,
            args.data_root,
            "val",
            transforms=transforms_img_val,
            return_contralateral_asymmetry=want_ct,
        )

    pin_mem = bool(args.pin_memory and device == "cuda")
    loader_kw = {"num_workers": args.num_workers, "pin_memory": pin_mem}
    if args.num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = max(2, int(args.prefetch_factor))

    collate_fn = collate_multiview_exam if ablation_cfg.use_multiview else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=args.schuffle,
        collate_fn=collate_fn,
        **loader_kw,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        **loader_kw,
    )

    # Define paths for model checkpoint and logging
    model_path = f"model_risk_prediction_training_id_{args.id_training}_last_epoch.pth"
    log_path = f"train_risk_prediction_training_id_{args.id_training}.log"
    path_out_model = os.path.join(args.path_out_dir, model_path)
    path_logger = os.path.join(args.path_out_dir, log_path)
    os.makedirs(args.path_out_dir, exist_ok=True)
    ablation_cfg.save_json(
        args.path_out_dir,
        extra={
            "id_training": args.id_training,
            "path_registration_ckpt": reg_ckpt,
            "batch_size": args.batch_size,
            "num_epochs": args.num_epochs,
        },
    )

    aggl_fwd = args.risk_model_type in AGGL_FORWARD_TYPES and not ablation_cfg.use_multiview
    if img_cuda:
        if aggl_fwd:
            use_amp = bool(args.risk_use_amp and not args.no_amp)
        else:
            use_amp = not args.no_amp
    else:
        use_amp = False
    print(f"Training on device: {device}")
    if img_cuda:
        print(
            f"CUDA perf: AMP={use_amp} | cudnn.benchmark={torch.backends.cudnn.benchmark} | "
            f"batch_size={args.batch_size} | num_workers={args.num_workers}"
        )
    print(f"Model will be saved to: {path_out_model}")
    print(f"Log will be saved to: {path_logger}")

    resume_path = ""
    if (args.resume_checkpoint or "").strip():
        resume_path = (args.resume_checkpoint or "").strip()
    elif args.resume_latest:
        resume_path = os.path.join(
            args.path_out_dir, f"checkpoint_risk_latest_id_{args.id_training}.pth"
        )

    # Choose appropriate training loop based on image alignment flag
    if args.use_img_alignment == "True":
        metrics_csv = os.path.join(
            args.path_out_dir,
            f"risk_metrics_cindex_auc_per_epoch_id_{args.id_training}.csv",
        )
        train_val_jointly_img_alignment(
            train_loader,
            validation_loader,
            device,
            args.learning_rate,
            args.weight_decay,
            args.num_epochs,
            path_logger,
            path_out_model,
            args.id_training,
            args.use_scheduler,
            args.path_out_dir,
            args.accumulation_steps,
            args.patience_lr_scheduler,
            args.patience,
            args.use_img_feat_alignment,
            args.lr_decay,
            args.dataset,
            path_registration_ckpt=(args.path_registration_ckpt or "").strip() or None,
            metrics_csv_path=metrics_csv,
            use_wandb=not args.no_wandb,
            use_amp=use_amp,
            resume_checkpoint_path=resume_path or None,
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
            risk_weight_fused=args.risk_weight_fused,
            risk_weight_cur=args.risk_weight_cur,
            risk_weight_pri=args.risk_weight_pri,
            rank_loss_weight=args.rank_loss_weight,
            rank_margin=args.rank_margin,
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
            save_roi_visualizations=args.save_roi_visualizations,
            ablation_cfg=ablation_cfg,
        )
    else:
        train_val_jointly(
            train_loader,
            validation_loader,
            device,
            args.learning_rate,
            args.weight_decay,
            args.num_epochs,
            path_logger,
            path_out_model,
            args.id_training,
            args.use_scheduler,
            args.path_out_dir,
            args.accumulation_steps,
            args.patience_lr_scheduler,
            args.patience,
            args.use_reg_loss,
            args.lambda_regu,
            args.lr_decay,
            args.no_feat_Alignment,
            risk_weight_fused=args.risk_weight_fused,
            risk_weight_cur=args.risk_weight_cur,
            risk_weight_pri=args.risk_weight_pri,
            rank_loss_weight=args.rank_loss_weight,
            rank_margin=args.rank_margin,
        )

if __name__ == "__main__":
    main()
