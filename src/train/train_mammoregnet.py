import csv
import os
import time
from contextlib import nullcontext

import torch
from tqdm import tqdm

from src.models.MammoRegNet import MammoRegNet
from src.train.losses_mammoregnet import NCC, Regu_loss
from src.utils.utils import NJD_percentage, checkpoint, create_logger


def _append_metrics_csv(csv_path, row, fieldnames):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    new_file = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerow(row)


def _save_full_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    completed_epoch,
    best_val_ncc,
    run_id,
):
    payload = {
        "completed_epoch": completed_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_ncc": best_val_ncc,
        "run_id": run_id,
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    else:
        payload["scheduler_state_dict"] = None
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    else:
        payload["scaler_state_dict"] = None
    torch.save(payload, path)


def train_val(
    train_loader,
    valid_loader,
    device,
    learning_rate,
    weight_decay,
    num_epochs,
    path_loggger,
    path_model,
    path_out,
    id,
    use_scheduler,
    max_iterations,
    resume_checkpoint=None,
    use_wandb=True,
    use_amp=True,
    csv_path=None,
    dataset_name="EMBED",
):
    print("[INFO] Starting training...")
    start_time = time.time()

    logger = create_logger(path_loggger)
    logger.info(f"Training for {num_epochs} epochs (dataset={dataset_name})")

    use_amp = bool(use_amp and device == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if device == "cuda" else None

    model = MammoRegNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    scheduler = None
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.97)
        logger.info("Using ExponentialLR scheduler")

    wandb = None
    if use_wandb:
        try:
            import wandb as _wandb

            wandb = _wandb
            wandb.init(
                project="mammoregnet_registration",
                config={
                    "optimizer": "Adam",
                    "architecture": "MammoRegNet",
                    "dataset": dataset_name,
                    "epochs": num_epochs,
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "amp": use_amp,
                },
            )
            wandb.define_metric("epoch", hidden=True)
            for name in [
                "Training Total Loss",
                "Training Loss Segmentation (MSE)",
                "Training Loss NCC",
                "Training Loss NCC only affine",
                "Training Loss Regularisation",
                "Validation Loss NCC ",
                "Validation Loss NCC only affine",
                "Validation NJD",
            ]:
                wandb.define_metric(name, step_metric="epoch")
        except Exception as e:
            logger.warning(f"WandB disabled ({e}); continuing without online logging.")
            wandb = None

    Loss_ncc = NCC
    Loss_regu = Regu_loss
    lambda_regu = 1.0
    best_val_ncc = float("inf")

    latest_ckpt_path = os.path.join(path_out, f"checkpoint_latest_id_{id}.pth")
    best_model_path = os.path.join(path_out, f"best_model_registration_id_{id}.pth")

    start_epoch = 0
    if resume_checkpoint and os.path.isfile(resume_checkpoint):
        try:
            ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None and scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None and scaler is not None:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception:
                logger.warning("Could not load GradScaler state; continuing with a fresh scaler.")
        start_epoch = int(ckpt.get("completed_epoch", -1)) + 1
        best_val_ncc = float(ckpt.get("best_val_ncc", best_val_ncc))
        logger.info(
            f"Resumed from {resume_checkpoint} at epoch {start_epoch} "
            f"(best_val_ncc={best_val_ncc:.6f})"
        )
        print(
            f"[INFO] Resumed from {resume_checkpoint} | next epoch index {start_epoch} | "
            f"best val NCC loss so far: {best_val_ncc:.6f}"
        )
    elif resume_checkpoint:
        logger.warning(f"Resume path not found: {resume_checkpoint}; training from scratch.")

    csv_fields = [
        "epoch",
        "train_total_loss",
        "train_ncc_loss",
        "train_regu_loss",
        "train_ncc_affine",
        "val_ncc_loss",
        "val_ncc_affine",
        "val_njd",
        "lr",
        "is_best",
        "epoch_time_sec",
    ]
    if csv_path is None:
        csv_path = os.path.join(path_out, f"training_metrics_id_{id}.csv")

    if start_epoch >= num_epochs:
        logger.info(f"start_epoch ({start_epoch}) >= num_epochs ({num_epochs}); nothing to run.")
        print("[INFO] Training already complete for this run; saving current weights as final.")
        torch.save(model.state_dict(), path_model)
        return

    epochs_remaining = num_epochs - start_epoch
    epoch_range = range(start_epoch, num_epochs)
    amp_ctx = torch.cuda.amp.autocast if use_amp else nullcontext

    for epoch in tqdm(epoch_range, desc="Epoch", total=epochs_remaining):
        epoch_t0 = time.time()
        torch.cuda.empty_cache()
        logger.info(f"Epoch {epoch}/{num_epochs}")

        model.train()
        total_loss, regu_loss_sum, ncc_loss_sum, ncc_affine_sum = 0.0, 0.0, 0.0, 0.0
        counter = 0

        for batch_idx, batch in enumerate(train_loader):
            if counter >= max_iterations:
                break
            counter += 1

            img_fix = batch["img_fix"].to(device, non_blocking=True)
            img_mov = batch["img_mov"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                pred = model(img_fix, img_mov)
                ncc_final = Loss_ncc().loss(img_fix, pred[0])
                ncc_affine = Loss_ncc().loss(img_fix, pred[2])
                ncc_loss = (1 - ncc_affine) + (1 - ncc_final)
                regu_loss = Loss_regu(pred[1])
                loss = ncc_loss + lambda_regu * regu_loss

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            regu_loss_sum += regu_loss.item()
            ncc_loss_sum += ncc_loss.item()
            ncc_affine_sum += (1 - ncc_affine).item()

        if counter == 0:
            logger.error("No training batches in this epoch; check DataLoader / max_iterations.")
            raise RuntimeError("Training loop ran zero iterations.")

        if scheduler is not None:
            scheduler.step()

        total_loss /= counter
        regu_loss_sum /= counter
        ncc_loss_sum /= counter
        ncc_affine_sum /= counter

        lr = optimizer.param_groups[0]["lr"]

        if wandb is not None:
            wandb.log(
                {
                    "epoch": epoch,
                    "Training Total Loss": total_loss,
                    "Training Loss Regularisation": regu_loss_sum,
                    "Training Loss NCC": ncc_loss_sum,
                    "Training Loss NCC only affine": ncc_affine_sum,
                }
            )

        logger.info(
            f"Train | total={total_loss:.6f} ncc={ncc_loss_sum:.6f} regu={regu_loss_sum:.6f} "
            f"ncc_affine={ncc_affine_sum:.6f} lr={lr:.2e}"
        )
        print(
            f"\n=== Epoch {epoch + 1}/{num_epochs} (index {epoch}) | TRAIN ===\n"
            f"  total_loss={total_loss:.6f}  ncc_loss={ncc_loss_sum:.6f}  "
            f"regu={regu_loss_sum:.6f}  ncc_affine_term={ncc_affine_sum:.6f}  lr={lr:.2e}"
        )

        model.eval()
        val_total_ncc, val_ncc_affine, val_njd_total = 0.0, 0.0, 0.0
        val_counter = 0
        with torch.no_grad():
            for idx, batch_val in enumerate(valid_loader):
                if val_counter >= max_iterations:
                    break
                val_counter += 1

                img_fix_val = batch_val["img_fix"].to(device, non_blocking=True)
                img_mov_val = batch_val["img_mov"].to(device, non_blocking=True)

                with amp_ctx():
                    pred = model(img_fix_val, img_mov_val)
                    ncc_final = Loss_ncc().loss(img_fix_val, pred[0])
                    ncc_affine = Loss_ncc().loss(img_fix_val, pred[2])
                    ncc_loss = (1 - ncc_affine) + (1 - ncc_final)

                val_total_ncc += ncc_loss.item()
                val_ncc_affine += (1 - ncc_affine).item()

                flow = pred[1].detach().cpu().permute(0, 2, 3, 1).numpy()
                val_njd_total += NJD_percentage(flow)

        if val_counter == 0:
            logger.error("No validation batches; check validation DataLoader / max_iterations.")
            raise RuntimeError("Validation loop ran zero iterations.")

        val_ncc_loss = val_total_ncc / val_counter
        val_ncc_affine_loss = val_ncc_affine / val_counter
        val_njd = val_njd_total / val_counter

        is_best = val_ncc_loss < best_val_ncc
        if is_best:
            best_val_ncc = val_ncc_loss
            checkpoint(model, best_model_path)
            logger.info(f"New best model (val NCC loss {best_val_ncc:.6f}) -> {best_model_path}")

        if wandb is not None:
            wandb.log(
                {
                    "epoch": epoch,
                    "Validation Loss NCC ": val_ncc_loss,
                    "Validation Loss NCC only affine": val_ncc_affine_loss,
                    "Validation NJD": val_njd,
                }
            )

        logger.info(
            f"Val   | ncc_loss={val_ncc_loss:.6f} ncc_affine={val_ncc_affine_loss:.6f} "
            f"njd={val_njd:.6f} best={best_val_ncc:.6f}"
        )
        epoch_time = time.time() - epoch_t0
        print(
            f"=== Epoch {epoch + 1}/{num_epochs} | VAL ===\n"
            f"  val_ncc_loss={val_ncc_loss:.6f}  val_ncc_affine={val_ncc_affine_loss:.6f}  "
            f"val_njd={val_njd:.6f}  best_val_ncc_loss={best_val_ncc:.6f}  "
            f"is_best={is_best}  ({epoch_time:.1f}s)\n"
        )

        _append_metrics_csv(
            csv_path,
            {
                "epoch": epoch,
                "train_total_loss": total_loss,
                "train_ncc_loss": ncc_loss_sum,
                "train_regu_loss": regu_loss_sum,
                "train_ncc_affine": ncc_affine_sum,
                "val_ncc_loss": val_ncc_loss,
                "val_ncc_affine": val_ncc_affine_loss,
                "val_njd": val_njd,
                "lr": lr,
                "is_best": int(is_best),
                "epoch_time_sec": round(epoch_time, 3),
            },
            csv_fields,
        )

        _save_full_checkpoint(
            latest_ckpt_path,
            model,
            optimizer,
            scheduler,
            scaler,
            completed_epoch=epoch,
            best_val_ncc=best_val_ncc,
            run_id=id,
        )

    total_time = time.time() - start_time
    logger.info(f"Total training time: {total_time:.2f}s")
    print(f"[INFO] Total training time: {total_time:.2f}s")

    print("[INFO] Saving final model (state_dict)...")
    torch.save(model.state_dict(), path_model)

    if wandb is not None:
        artifact = wandb.Artifact("model", type="model")
        artifact.add_file(path_model)
        wandb.log_artifact(artifact)
        wandb.finish()
