import argparse
import os
import random

import albumentations as A
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from src.dataloaders.MammoRegNet.dataset_csaw import CSAWCCRegistrationDataset
from src.dataloaders.MammoRegNet.dataset_embed import EMBEDRegistrationDataset
from src.train.train_mammoregnet import train_val


def parse_arguments():
    parser = argparse.ArgumentParser(description="Training script for MammoRegNet registration (EMBED / CSAW).")

    # Paths and dataset
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of the dataset (expects train/ and val/)")
    parser.add_argument("--path_out_dir", type=str, required=True, help="Output directory for models, logs, CSV, checkpoints")
    parser.add_argument("--id_training", type=int, required=True, help="Training ID used for naming outputs")
    parser.add_argument("--dataset", type=str, choices=["EMBED", "CSAW"], required=True, help="Dataset to use")

    # Training settings
    parser.add_argument("--augmentations", action="store_true", help="Use data augmentations (normalize + tensor)")
    parser.add_argument("--use_scheduler", action="store_true", help="Use ExponentialLR scheduler (gamma=0.97)")
    parser.add_argument("--max_iterations", type=int, default=75, help="Max batches per epoch (train and val); cap for speed/debug")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay for optimizer")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of training epochs")

    # DataLoader params (tuned for strong desktop + RTX 4080; lower batch_size if OOM)
    parser.add_argument("--batch_size", type=int, default=16, help="Per-GPU batch size (16 + AMP is a safe starting point on 16GB)")
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers (0 = main process only; 8 uses CPU well)")
    parser.add_argument("--prefetch_factor", type=int, default=4, help="Batches prefetched per worker (only if num_workers>0)")
    parser.add_argument("--persistent_workers", action="store_true", help="Keep worker processes alive between epochs")
    parser.add_argument("--no_shuffle", action="store_true", help="Disable training shuffle (default: shuffle on)")

    # Performance / logging
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision (CUDA only)")
    parser.add_argument("--no_wandb", action="store_true", help="Skip Weights & Biases")
    parser.add_argument("--deterministic", action="store_true", help="Reproducible mode (disables cudnn.benchmark)")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to full checkpoint (checkpoint_latest_id_*.pth). Empty = train from scratch.",
    )
    parser.add_argument(
        "--resume_latest",
        action="store_true",
        help="Resume from path_out_dir/checkpoint_latest_id_<id_training>.pth",
    )
    parser.add_argument(
        "--metrics_csv",
        type=str,
        default="",
        help="Optional path for per-epoch metrics CSV (default: path_out_dir/training_metrics_id_<id>.csv)",
    )

    # Reproducibility
    parser.add_argument("--seed", type=int, default=2023)

    return parser.parse_args()


def main():
    args = parse_arguments()

    os.makedirs(args.path_out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if args.deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        else:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        if args.deterministic:
            torch.use_deterministic_algorithms(False)

    shuffle_train = not args.no_shuffle

    transforms_img = (
        A.Compose([
            A.Normalize(mean=[0.176, 0.176, 0.176], std=[0.218, 0.218, 0.218]),
            ToTensorV2(),
        ])
        if args.augmentations
        else None
    )

    if args.dataset == "EMBED":
        train_dataset = EMBEDRegistrationDataset(args.data_root, "train", transforms=transforms_img)
        validation_dataset = EMBEDRegistrationDataset(args.data_root, "val", transforms=transforms_img)
    else:
        train_dataset = CSAWCCRegistrationDataset(args.data_root, "train", transforms=transforms_img)
        validation_dataset = CSAWCCRegistrationDataset(args.data_root, "val", transforms=transforms_img)

    pin_memory = device == "cuda"
    loader_common = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
    }
    if args.num_workers > 0:
        loader_common["prefetch_factor"] = args.prefetch_factor
        if args.persistent_workers:
            loader_common["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        shuffle=shuffle_train,
        drop_last=True,
        **loader_common,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        drop_last=False,
        **loader_common,
    )

    model_filename = f"model_registration_training_id_{args.id_training}_last_epoch.pth"
    log_filename = f"train_registration_training_id_{args.id_training}.log"
    path_out_model = os.path.join(args.path_out_dir, model_filename)
    path_logger = os.path.join(args.path_out_dir, log_filename)
    csv_path = args.metrics_csv or os.path.join(args.path_out_dir, f"training_metrics_id_{args.id_training}.csv")

    if args.resume.strip():
        resume_path = args.resume.strip()
    elif args.resume_latest:
        resume_path = os.path.join(args.path_out_dir, f"checkpoint_latest_id_{args.id_training}.pth")
        print(f"[INFO] --resume_latest: using {resume_path}")
    else:
        resume_path = ""

    print(f"Device: {device} | cudnn.benchmark={getattr(torch.backends.cudnn, 'benchmark', 'n/a')}")
    print(f"Dataset: {args.dataset} | data_root: {args.data_root}")
    print(f"batch_size={args.batch_size} num_workers={args.num_workers} amp={not args.no_amp and device == 'cuda'}")
    print(f"Outputs: model={path_out_model} | log={path_logger} | metrics CSV={csv_path}")
    print(f"Checkpoints: latest= {os.path.join(args.path_out_dir, f'checkpoint_latest_id_{args.id_training}.pth')}")
    print(f"Best weights (lowest val NCC loss): {os.path.join(args.path_out_dir, f'best_model_registration_id_{args.id_training}.pth')}")

    train_val(
        train_loader,
        validation_loader,
        device,
        args.learning_rate,
        args.weight_decay,
        args.num_epochs,
        path_logger,
        path_out_model,
        args.path_out_dir,
        args.id_training,
        args.use_scheduler,
        args.max_iterations,
        resume_checkpoint=resume_path if resume_path else None,
        use_wandb=not args.no_wandb,
        use_amp=not args.no_amp,
        csv_path=csv_path,
        dataset_name=args.dataset,
    )


if __name__ == "__main__":
    main()
