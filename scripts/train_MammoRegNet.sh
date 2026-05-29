#!/usr/bin/env bash
# MammoRegNet registration training (EMBED or CSAW).
# After each epoch: prints train/val metrics, appends CSV, saves checkpoint_latest_id_<id>.pth (full resume),
# and best_model_registration_id_<id>.pth (weights only, lowest val_ncc_loss).
#
# Resume: add --resume_latest or --resume /path/to/checkpoint_latest_id_<id>.pth

set -euo pipefail

DATA_ROOT_PATH="${DATA_ROOT_PATH:-PATH_TO_DATA_ROOT}"
OUTPUT_DIR_PATH="${OUTPUT_DIR_PATH:-PATH_TO_OUTPUT_DIRECTORY}"
TRAINING_ID="${TRAINING_ID:-1}"
DATASET="${DATASET:-EMBED}"

mkdir -p "$OUTPUT_DIR_PATH"

python src/train/main_train_mammoregnet.py \
  --data_root "$DATA_ROOT_PATH" \
  --path_out_dir "$OUTPUT_DIR_PATH" \
  --id_training "$TRAINING_ID" \
  --dataset "$DATASET" \
  --batch_size 16 \
  --num_workers 8 \
  --prefetch_factor 4 \
  --persistent_workers \
  --use_scheduler \
  --no_wandb
