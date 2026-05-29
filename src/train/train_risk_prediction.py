import builtins
import csv
import json
import os
import time
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from src.models.MammoRegNet import MammoRegNet
from src.models.alignment_guided_global_local_risk_net import AlignmentGuidedGlobalLocalRiskNet
from src.models.model_combined_alignment_risk import (
    CombinedAlignmentRiskModel, CombinedImgAlignmentRiskModel,
    CombinedImgAlignmentRiskModel_downsample_img_deformation_field,
    RiskModelNoAlignment)
from src.risk.risk_ablation_config import RiskAblationConfig
from src.risk.risk_aggl_presets import AGGL_FORWARD_TYPES, AGGL_PRESETS, parse_aggl_tri_state
from src.risk.risk_forward import aggl_forward_kw, forward_risk_model
from src.risk.risk_model_factory import build_imgalign_risk_model
from src.utils.c_index import get_censoring_dist
from src.utils.utils import *

# Re-export for scripts that import from train_risk_prediction
_aggl_forward_kw = aggl_forward_kw


def _reduce_lr_on_plateau(optimizer, *, mode: str, factor: float, patience: int):
    """torch>=2.11 removed ReduceLROnPlateau(verbose=...)."""
    try:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, verbose=True
        )
    except TypeError:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience
        )


def _cuda_autocast(device: str, enabled: bool):
    if enabled and device == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _pairwise_ranking_loss(pred_curve, event_times, event_observed, margin=0.0):
    """
    Pairwise hinge ranking loss on fused risk scores.
    Comparable pair: sample i has observed event and happens before sample j.
    """
    if pred_curve.ndim != 2 or pred_curve.size(0) < 2:
        return pred_curve.new_zeros(())

    # Use 1-5y risks and average them into a scalar ranking score.
    risk_score = pred_curve[:, :-1].mean(dim=1)
    t = event_times.float().view(-1, 1)
    e = event_observed.float().view(-1, 1)
    s = risk_score.view(-1, 1)

    comparable = (e == 1.0) & (t < t.T)
    if comparable.sum() == 0:
        return pred_curve.new_zeros(())

    pair_margin = margin - (s - s.T)
    pair_loss = F.relu(pair_margin)
    return (pair_loss * comparable.float()).sum() / comparable.float().sum()


def _save_risk_imgalign_full_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    completed_epoch,
    best_c_index,
    best_epoch,
    patience_counter,
    run_id,
    use_amp,
):
    payload = {
        "completed_epoch": int(completed_epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_c_index": float(best_c_index),
        "best_epoch": int(best_epoch),
        "patience_counter": int(patience_counter),
        "run_id": int(run_id),
        "use_amp": bool(use_amp),
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    else:
        payload["scheduler_state_dict"] = None
    if scaler is not None and use_amp:
        payload["scaler_state_dict"] = scaler.state_dict()
    else:
        payload["scaler_state_dict"] = None
    torch.save(payload, path)


def train_val_jointly(
    train_loader,
    valid_loader,
    device,
    learning_rate,
    weight_decay,
    num_epochs,
    path_loggger,
    path_model,
    id,
    use_scheduler,
    out_dir,
    accumulation_steps,
    patience_lr_scheduler,
    patience,
    use_reg_loss,
    lambda_regu,
    lr_decay,
    no_feat_Alignment,
    risk_weight_fused=1.0,
    risk_weight_cur=0.2,
    risk_weight_pri=0.2,
    rank_loss_weight=0.0,
    rank_margin=0.0,
):
    print("[INFO] Training the network...")
    start_time = time.time()

    # Initialize logger
    logger = create_logger(path_loggger)
    logger.info(f"Number of Training Epochs: {num_epochs}")

    # Initialize model
    model_cls = RiskModelNoAlignment if no_feat_Alignment == "True" else CombinedAlignmentRiskModel
    model_risk = model_cls(num_years=5).to(device)

    optimizer = torch.optim.Adam(model_risk.parameters(), lr=learning_rate, weight_decay=weight_decay)

    scheduler = None
    if use_scheduler == "True":
        scheduler = _reduce_lr_on_plateau(
            optimizer, mode="max", factor=lr_decay, patience=patience_lr_scheduler
        )
        print("Scheduler Initialized:", scheduler)

    # Initialize WandB
    if wandb is None:
        print("[WARN] wandb is not installed; training without W&B logging.")
    else:
        wandb.init(
            project="EMBED_Risk_Prediction",
            config={
                "optimizer": optimizer.__class__.__name__,
                "architecture": "TemporalRiskPrediction",
                "dataset": "EMBED",
                "epochs": num_epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "model": model_risk.__class__.__name__,
            },
        )

        # Define metrics
        wandb.define_metric("epoch", hidden=True)
        for metric in [
            "Training Loss", "Training Accuracy", "Training Alignment Loss", "Training Risk Loss",
            "Validation Validation Risk Loss", "Validation Alignment L2 Loss",
            "Training C-index", "Validation C-index",
            "Year 1 AUC", "Year 2 AUC", "Year 3 AUC", "Year 4 AUC", "Year 5 AUC"
        ]:
            wandb.define_metric(metric, step_metric="epoch")

    # Prepare losses
    alignment_loss_fn = nn.MSELoss()  # L2 loss for alignment
    Loss_regu = Regu_loss

    # Early Stopping
    best_c_index = 0
    patience_counter = 0

    # Training/Validation Loops
    for epoch in tqdm(range(num_epochs), desc="Epochs"):
        print(f"[INFO] Epoch: {epoch}")
        logger.info(f"##### Epoch: {epoch} #####")

        model_risk.train()
        running = {
            "loss": 0.0,
            "alignment_loss": 0.0,
            "alignment_loss_before": 0.0,
            "risk_loss": 0.0,
        }

        counter = 0
        all_preds, all_times, all_events = [], [], []

        for idx, batch in enumerate(train_loader):
            torch.cuda.empty_cache()
            counter += 1

            # Move data to device
            current_image = batch["current_image"].to(device, dtype=torch.float32)
            prior_image = batch["previous_image"].to(device, dtype=torch.float32)
            time_gap = batch["time_gap"].to(device)
            event_times_batch = batch["event_times"].to(device, dtype=torch.float32)
            event_observed_batch = batch["event_observed"]
            target = batch["target"]
            target_prior = batch["target_prior"]
            y_mask = batch["y_mask"]
            y_mask_prior = batch["y_mask_prior"]

            # Forward pass
            outputs = model_risk(current_image, prior_image, time_gap)
            del current_image, prior_image

            # Alignment loss
            if no_feat_Alignment != "True":
                aligned_prior = outputs["aligned_prior_feature"]
                current_features = outputs["current_feature"]
                prior_feature = outputs["prior_feature_before_alignment"]

                alignment_loss = alignment_loss_fn(aligned_prior, current_features)
                alignment_loss_before = alignment_loss_fn(prior_feature, current_features)
                running["alignment_loss"] += alignment_loss.item()
                running["alignment_loss_before"] += alignment_loss_before.item()

            # Risk loss
            pred = outputs["risk_prediction"]
            risk_loss_fused = get_risk_loss_BCE(pred["pred_fused"], target, y_mask)
            risk_loss_cur = get_risk_loss_BCE(pred["pred_cur"], target, y_mask)
            risk_loss_pri = get_risk_loss_BCE(pred["pred_pri"], target_prior, y_mask_prior)

            weighted_risk_loss = (
                (risk_weight_fused * risk_loss_fused)
                + (risk_weight_cur * risk_loss_cur)
                + (risk_weight_pri * risk_loss_pri)
            )
            rank_loss = (
                _pairwise_ranking_loss(
                    pred["pred_fused"],
                    event_times_batch,
                    event_observed_batch.to(device),
                    margin=rank_margin,
                )
                if rank_loss_weight > 0
                else pred["pred_fused"].new_zeros(())
            )
            risk_loss = weighted_risk_loss + (rank_loss_weight * rank_loss)
            running["risk_loss"] += risk_loss.item()

            # Total loss
            if no_feat_Alignment == "True":
                total_loss = risk_loss
            else:
                regu_loss = Loss_regu(outputs["deformation_field"].permute(0, 2, 3, 1)) if use_reg_loss == "True" else 0
                total_loss = risk_loss + (alignment_loss / 100) + (
                    lambda_regu * regu_loss if use_reg_loss == "True" else 0)

            # Gradient accumulation
            total_loss = total_loss / accumulation_steps
            total_loss.backward()

            if (idx + 1) % accumulation_steps == 0 or (idx + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            running["loss"] += total_loss.item()
            all_preds.append(pred["pred_fused"].detach().cpu().numpy())
            all_times.append(event_times_batch.cpu().numpy())
            all_events.append(event_observed_batch.cpu().numpy())

        # Evaluation metrics
        preds = np.concatenate(all_preds, axis=0)
        times = np.concatenate(all_times, axis=0)
        events = np.concatenate(all_events, axis=0)
        censoring = get_censoring_dist(times, events)
        c_index = concordance_index_ipcw(times, preds, events, censoring)

        avg_loss = running["loss"] / counter
        avg_align = running["alignment_loss"] / counter
        avg_risk = running["risk_loss"] / counter

        if wandb is not None:
            wandb.log({
                "epoch": epoch,
                "Training C-index": c_index,
                "Training Loss": avg_loss,
                "Training Alignment Loss": avg_align,
                "Training Risk Loss": avg_risk,
            })

        print(f"[Epoch {epoch}] Total Loss: {avg_loss:.4f} | Alignment Loss: {avg_align:.4f} | Risk Loss: {avg_risk:.4f}")

        ##################      Validation      ###################

        with torch.inference_mode():
            model_risk.eval()
            valid_loss_total = 0.0
            alignment_loss_total = 0.0
            alignment_loss_before_total = 0.0
            risk_loss_total = 0.0

            predictions, event_observed, event_times = [], [], []
            num_batches = len(valid_loader)

            for batch in valid_loader:
                torch.cuda.empty_cache()

                # Extract batch data
                curr_img = batch["current_image"].to(device).float()
                prior_img = batch["previous_image"].to(device).float()
                time_gap = batch["time_gap"].to(device)
                event_times_batch = batch["event_times"]
                event_observed_batch = batch["event_observed"]
                y_mask = batch["y_mask"]
                y_mask_prior = batch["y_mask_prior"]
                target = batch["target"]
                target_prior = batch["target_prior"]

                # Model forward pass
                outputs = model_risk(curr_img, prior_img, time_gap)
                del curr_img, prior_img

                # Alignment Loss
                if no_feat_Alignment != "True":
                    aligned_prior = outputs["aligned_prior_feature"]
                    current_feat = outputs["current_feature"]
                    prior_feat = outputs["prior_feature_before_alignment"]

                    alignment_loss = alignment_loss_fn(aligned_prior, current_feat)
                    alignment_loss_before = alignment_loss_fn(prior_feat, current_feat)

                    alignment_loss_total += alignment_loss.item()
                    alignment_loss_before_total += alignment_loss_before.item()

                # Risk Loss
                risk_preds = outputs["risk_prediction"]
                loss_fused = get_risk_loss_BCE(risk_preds["pred_fused"], target, y_mask)
                loss_cur = get_risk_loss_BCE(risk_preds["pred_cur"], target, y_mask)
                loss_pri = get_risk_loss_BCE(risk_preds["pred_pri"], target_prior, y_mask_prior)
                weighted_risk_loss = (
                    (risk_weight_fused * loss_fused)
                    + (risk_weight_cur * loss_cur)
                    + (risk_weight_pri * loss_pri)
                )
                rank_loss = (
                    _pairwise_ranking_loss(
                        risk_preds["pred_fused"],
                        event_times_batch.to(device, dtype=torch.float32),
                        event_observed_batch.to(device),
                        margin=rank_margin,
                    )
                    if rank_loss_weight > 0
                    else risk_preds["pred_fused"].new_zeros(())
                )
                risk_loss = weighted_risk_loss + (rank_loss_weight * rank_loss)
                risk_loss_total += risk_loss.item()

                # Total loss
                total_loss = risk_loss + (alignment_loss / 100) if no_feat_Alignment != "True" else risk_loss
                valid_loss_total += total_loss.item()

                # Store predictions and labels
                predictions.append(risk_preds["pred_fused"].cpu().numpy())
                event_observed.append(event_observed_batch.cpu().numpy())
                event_times.append(event_times_batch.cpu().numpy())

            # Aggregate metrics
            predictions = np.concatenate(predictions, axis=0)
            event_times = np.concatenate(event_times, axis=0)
            event_observed = np.concatenate(event_observed, axis=0)

            # Compute AUCs
            aucs = compute_auc_x_year_auc(predictions, event_times, event_observed)
            for year, auc in aucs.items():
                print(f"Year {year + 1}: AUC = {auc:.4f}")
                if wandb is not None:
                    wandb.log({f"Year {year + 1} AUC": auc, "epoch": epoch})

            # Compute validation C-index
            censoring_dist = get_censoring_dist(event_times, event_observed)
            c_index_val = concordance_index_ipcw(event_times, predictions, event_observed, censoring_dist)

            # Scheduler update
            if use_scheduler == "True":
                scheduler.step(c_index_val)

            # Early stopping
            if c_index_val > best_c_index:
                best_c_index = c_index_val
                patience_counter = 0
                best_model_path = os.path.join(out_dir, f"best_model_risk_prediction_id-{id}.pth")
                torch.save(model_risk.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    early_stop_path = os.path.join(out_dir, f"early_stopping_risk_prediction_id-{id}.pth")
                    torch.save(model_risk.state_dict(), early_stop_path)
                    print("Early stopping triggered.")
                    break

            # Logging to WandB and console
            alignment_loss_avg = alignment_loss_total / num_batches
            risk_loss_avg = risk_loss_total / num_batches

            if wandb is not None:
                wandb.log({
                    "Validation Alignment L2 Loss": alignment_loss_avg,
                    "Validation Risk Loss": risk_loss_avg,
                    "Validation C-index": c_index_val,
                    "epoch": epoch,
                })

            logger.info(f"Validation Alignment L2 Loss: {alignment_loss_avg:.4f}")
            logger.info(f"Validation Risk Loss: {risk_loss_avg:.4f}")
            logger.info(f"Validation C-index: {c_index_val:.4f}")

            print(
                f"Epoch {epoch} - Val Alignment Loss: {alignment_loss_avg:.4f}, Risk Loss: {risk_loss_avg:.4f}, C-index: {c_index_val:.4f}")

    # Display total training time
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"[INFO] Total time taken to train the model: {elapsed_time:.2f}s")
    logger.info(f"Total time taken to train the model: {elapsed_time:.2f}s")

    # Save the final model
    print("[INFO] Saving final model ...")
    torch.save(model_risk.state_dict(), path_model)

    # Log model as artifact to Weights & Biases
    if wandb is not None:
        artifact = wandb.Artifact("model", type="model")
        artifact.add_file(path_model)
        wandb.log_artifact(artifact)
        wandb.finish()


def train_val_jointly_img_alignment(
    train_loader,
    valid_loader,
    device,
    learning_rate,
    weight_decay,
    num_epochs,
    path_loggger,
    path_model,
    id,
    use_scheduler,
    out_dir,
    accumulation_steps,
    patience_lr_scheduler,
    patience,
    use_img_feat_alignment,
    lr_decay,
    dataset,
    path_registration_ckpt=None,
    metrics_csv_path=None,
    use_wandb=True,
    use_amp=False,
    resume_checkpoint_path=None,
    use_roi_branch="False",
    roi_topk=3,
    roi_patch_size=64,
    roi_from_feature="False",
    diff_map_normalize="zscore",
    roi_aggregation="attention",
    roi_fused_mlp="True",
    roi_importance_mode="diff_abs_mean",
    roi_pair_encoding="mean",
    roi_time_conditioning="False",
    risk_weight_fused=1.0,
    risk_weight_cur=0.2,
    risk_weight_pri=0.2,
    rank_loss_weight=0.0,
    rank_margin=0.0,
    risk_model_type: str = "classic",
    aggl_roi_top_k: int = 4,
    aggl_roi_size: int = 224,
    aggl_lambda_pixel: float = 1.0,
    aggl_lambda_feature: float = 0.0,
    aggl_time_decay_gamma: float = 0.5,
    aggl_local_encoder_type: str = "resnet18",
    aggl_roi_pooling: str = "attention",
    aggl_use_roi: str = "auto",
    aggl_use_asymmetry: str = "auto",
    aggl_use_timedecay: str = "auto",
    save_roi_visualizations: bool = False,
    ablation_cfg: RiskAblationConfig | None = None,
    # Legacy kwargs (used if ablation_cfg is None)
    use_multiview_bilateral: bool = False,
    use_bilateral_asymmetry: bool = True,
    use_density: bool = False,
):
    print("[INFO] Training the network...")
    start_time = time.time()

    if ablation_cfg is None:
        ablation_cfg = RiskAblationConfig(
            use_roi_branch=use_roi_branch == "True",
            use_multiview=use_multiview_bilateral,
            use_bilateral_asymmetry=use_bilateral_asymmetry,
            use_density=use_density,
            use_img_alignment=True,
            risk_model_type=risk_model_type,
            dataset=dataset,
        )
        ablation_cfg.validate()

    for line in ablation_cfg.log_lines():
        print(line)

    # Initialize logger
    logger = create_logger(path_loggger)
    for line in ablation_cfg.log_lines():
        logger.info(line)
    logger.info(f"Number of Training Epochs: {num_epochs}")
    _dl_bs = getattr(train_loader, "batch_size", "unknown")
    _dl_nw = getattr(train_loader, "num_workers", 0)
    logger.info(
        f"DataLoader: batch_size={_dl_bs} | num_workers={_dl_nw} | "
        f"train_len={len(train_loader)} | val_len={len(valid_loader)}"
    )
    if device == "cuda" and torch.cuda.is_available():
        try:
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    logger.info(
        f"Outputs: train_log={path_loggger} | weights_last={path_model} | "
        f"checkpoint_latest={os.path.join(out_dir, f'checkpoint_risk_latest_id_{id}.pth')} | "
        f"checkpoint_end={os.path.join(out_dir, f'checkpoint_risk_last_id_{id}.pth')} | "
        f"best={os.path.join(out_dir, f'best_model_risk_prediction_id-{id}.pth')}"
    )
    use_amp = bool(use_amp and device == "cuda")
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp) if device == "cuda" else None
    )
    logger.info(f"Mixed precision (AMP): {use_amp} | device: {device}")
    logger.info(
        f"Risk loss weights: fused={risk_weight_fused} cur={risk_weight_cur} pri={risk_weight_pri} "
        f"| rank_loss_weight={rank_loss_weight} margin={rank_margin}"
    )
    logger.info(f"risk_model_type={risk_model_type}")
    logger.info(f"ablation_slug={ablation_cfg.experiment_slug}")

    checkpoint_slug = ablation_cfg.experiment_slug
    if risk_model_type in AGGL_FORWARD_TYPES and not ablation_cfg.use_multiview:
        checkpoint_slug = risk_model_type

    use_aggl_forward = (
        risk_model_type in AGGL_FORWARD_TYPES and not ablation_cfg.use_multiview
    )
    model_backend = "single_view"
    if use_aggl_forward:
        logger.info(
            f"AGGL config: roi_top_k={aggl_roi_top_k} roi_size={aggl_roi_size} "
            f"lambda_pixel={aggl_lambda_pixel} lambda_feature={aggl_lambda_feature} "
            f"time_decay_gamma={aggl_time_decay_gamma} local_encoder={aggl_local_encoder_type} "
            f"roi_pooling={aggl_roi_pooling} | overrides: use_roi={aggl_use_roi} "
            f"use_asymmetry={aggl_use_asymmetry} use_timedecay={aggl_use_timedecay}"
        )
    if use_roi_branch == "True":
        logger.info(
            f"ROI branch: topk={roi_topk} patch={roi_patch_size} "
            f"from_feature={roi_from_feature} norm={diff_map_normalize} "
            f"agg={roi_aggregation} fused_mlp={roi_fused_mlp} "
            f"importance={roi_importance_mode} pair={roi_pair_encoding} "
            f"time_cond={roi_time_conditioning}"
        )
        print(
            f"[INFO] ROI branch enabled | K={roi_topk} | patch_size={roi_patch_size} | "
            f"roi_from_feature={roi_from_feature} | diff_norm={diff_map_normalize} | "
            f"roi_agg={roi_aggregation} | importance={roi_importance_mode} | "
            f"pair_enc={roi_pair_encoding} | time_cond={roi_time_conditioning}"
        )

    if use_wandb and wandb is None:
        print("[WARN] wandb is not installed; disabling W&B for this run.")
        use_wandb = False

    # Load pre-trained registration model
    if path_registration_ckpt:
        path_saved_model = path_registration_ckpt
    else:
        path_saved_model = (
            "/storage/CsawCC/NICE-Trans_train_results/model_registration_training_id_125_last_epoch.pth"
            if dataset == "CSAW"
            else "/storage/EMBED/NICE-Trans_train_results_embed/model_registration_training_id_2_last_epoch.pth"
        )
    print("Path reg model:", path_saved_model)

    model_reg = MammoRegNet()
    try:
        reg_sd = torch.load(path_saved_model, map_location=device, weights_only=False)
    except TypeError:
        reg_sd = torch.load(path_saved_model, map_location=device)
    model_reg.load_state_dict(reg_sd)
    model_reg.to(device).eval()

    roi_kwargs = dict(
        use_roi_branch=use_roi_branch == "True",
        roi_topk=int(roi_topk),
        roi_patch_size=int(roi_patch_size),
        roi_from_feature=roi_from_feature == "True",
        diff_map_normalize=diff_map_normalize,
        roi_aggregation=roi_aggregation,
        roi_fused_mlp=roi_fused_mlp == "True",
        roi_importance_mode=roi_importance_mode,
        roi_pair_encoding=roi_pair_encoding,
        roi_time_conditioning=roi_time_conditioning == "True",
    )

    aggl_kw = dict(
        aggl_use_roi=aggl_use_roi,
        aggl_use_asymmetry=aggl_use_asymmetry,
        aggl_use_timedecay=aggl_use_timedecay,
        aggl_roi_top_k=aggl_roi_top_k,
        aggl_roi_size=aggl_roi_size,
        aggl_lambda_pixel=aggl_lambda_pixel,
        aggl_lambda_feature=aggl_lambda_feature,
        aggl_time_decay_gamma=aggl_time_decay_gamma,
        aggl_local_encoder_type=aggl_local_encoder_type,
        aggl_roi_pooling=aggl_roi_pooling,
    )
    model_risk, model_backend = build_imgalign_risk_model(
        ablation_cfg,
        model_reg,
        num_years=5,
        use_img_feat_alignment=use_img_feat_alignment == "True",
        roi_kwargs=roi_kwargs,
        aggl_kwargs=aggl_kw,
    )
    if use_aggl_forward:
        preset = AGGL_PRESETS[risk_model_type]
        logger.info(
            f"AGGL resolved toggles: use_roi={parse_aggl_tri_state(aggl_use_roi, preset['use_roi'])} "
            f"use_asymmetry={parse_aggl_tri_state(aggl_use_asymmetry, preset['use_asymmetry'])} "
            f"use_timedecay={parse_aggl_tri_state(aggl_use_timedecay, preset['use_timedecay'])}"
        )
    logger.info(f"Risk model class: {model_risk.__class__.__name__} | backend={model_backend}")
    print(f"[INFO] Model: {model_risk.__class__.__name__} | backend={model_backend}")
    model_risk.to(device)

    trainable_params = [p for p in model_risk.parameters() if p.requires_grad]
    n_reg_frozen = sum(p.numel() for p in model_reg.parameters())
    n_train = sum(p.numel() for p in trainable_params)
    logger.info(
        f"Parameters: trainable_risk={n_train} | registration_frozen_params={n_reg_frozen} "
        f"(MammoRegNet grads off)"
    )

    optimizer = torch.optim.Adam(
        trainable_params, lr=learning_rate, weight_decay=weight_decay
    )

    reg_param_ids = {builtins.id(p) for p in model_reg.parameters()}
    opt_param_ids = {builtins.id(p) for g in optimizer.param_groups for p in g["params"]}
    reg_in_opt = reg_param_ids & opt_param_ids
    if reg_in_opt:
        raise RuntimeError(
            f"MammoRegNet has {len(reg_in_opt)} tensors in the optimizer; "
            "frozen registration must be excluded from trainable_params."
        )
    logger.info(
        "Optimizer sanity check: zero overlap between MammoRegNet parameters "
        f"and optimizer ({len(trainable_params)} trainable tensors)."
    )

    scheduler = None
    if use_scheduler == "True":
        scheduler = _reduce_lr_on_plateau(
            optimizer, mode="max", factor=lr_decay, patience=patience_lr_scheduler
        )
        print("Scheduler initialized.")

    latest_ckpt_path = os.path.join(out_dir, f"checkpoint_risk_latest_id_{id}.pth")
    start_epoch = 0
    best_c_index = 0.0
    best_epoch = -1
    patience_counter = 0

    load_path = (resume_checkpoint_path or "").strip()
    if load_path and os.path.isfile(load_path):
        try:
            ckpt = torch.load(load_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(load_path, map_location=device)
        model_risk.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None and scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None and scaler is not None:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception as e:
                logger.warning(f"Could not load GradScaler state ({e}); continuing with a fresh scaler.")
        start_epoch = int(ckpt.get("completed_epoch", -1)) + 1
        best_c_index = float(ckpt.get("best_c_index", 0.0))
        best_epoch = int(ckpt.get("best_epoch", -1))
        patience_counter = int(ckpt.get("patience_counter", 0))
        logger.info(
            f"Resumed from {load_path} | next_epoch={start_epoch} | "
            f"best_c_index={best_c_index:.6f} | best_epoch={best_epoch} | patience_counter={patience_counter}"
        )
        print(
            f"[INFO] Resumed from {load_path} | next epoch index {start_epoch} | "
            f"best_c_index={best_c_index:.6f} | best_epoch={best_epoch}"
        )
    elif load_path:
        logger.warning(f"Resume checkpoint not found: {load_path}; training from scratch.")

    if start_epoch >= num_epochs:
        logger.info(
            f"Training already complete (start_epoch {start_epoch} >= num_epochs {num_epochs}); exiting."
        )
        print("[INFO] Nothing to train; exiting.")
        return

    if use_wandb:
        wandb.init(
            project="EMBED_Risk_Prediction",
            config={
                "optimizer": optimizer.__class__.__name__,
                "architecture": "TemporalRiskPrediction",
                "dataset": dataset,
                "epochs": num_epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "model": model_risk.__class__.__name__,
                "registration_ckpt": path_saved_model,
                "use_amp": use_amp,
                "use_roi_branch": use_roi_branch,
                "roi_topk": roi_topk,
                "roi_patch_size": roi_patch_size,
                "roi_from_feature": roi_from_feature,
                "diff_map_normalize": diff_map_normalize,
                "roi_aggregation": roi_aggregation,
                "roi_fused_mlp": roi_fused_mlp,
                "roi_importance_mode": roi_importance_mode,
                "roi_pair_encoding": roi_pair_encoding,
                "roi_time_conditioning": roi_time_conditioning,
                "risk_model_type": risk_model_type,
                "aggl_forward": use_aggl_forward,
            },
        )

        wandb.define_metric("epoch", hidden=True)
        for metric in [
            "Training Loss", "Training Accuracy", "Training Alignment Loss", "Training Risk Loss",
            "Validation Validation Risk Loss", "Validation Alignment L2 Loss",
            "Training C-index", "Validation C-index",
            "Year 1 AUC", "Year 2 AUC", "Year 3 AUC", "Year 4 AUC", "Year 5 AUC",
            "Validation macro mean AUC",
        ]:
            wandb.define_metric(metric, step_metric="epoch")
    else:
        print("[INFO] WandB disabled for this run.")

    metrics_csv_path = metrics_csv_path or os.path.join(
        out_dir, f"train_risk_metrics_id_{id}.csv"
    )
    logger.info(f"Per-epoch metrics CSV: {metrics_csv_path}")
    _m_dir = os.path.dirname(metrics_csv_path)
    if _m_dir:
        os.makedirs(_m_dir, exist_ok=True)
    metric_fieldnames = [
        "epoch",
        "train_risk_loss",
        "val_risk_loss",
        "val_align_l2",
        "c_index_train",
        "c_index_val",
        "c_index_train_pct",
        "c_index_val_pct",
        "auc_1y",
        "auc_2y",
        "auc_3y",
        "auc_4y",
        "auc_5y",
        "auc_macro_mean",
        "risk_model_type",
    ]
    metrics_csv_new = not os.path.isfile(metrics_csv_path)
    metrics_csv_file = open(metrics_csv_path, "a", newline="", encoding="utf-8")
    metrics_writer = csv.DictWriter(metrics_csv_file, fieldnames=metric_fieldnames)
    if metrics_csv_new:
        metrics_writer.writeheader()

    eval_log_path = os.path.join(out_dir, f"risk_eval_per_epoch_id_{id}.log")
    eval_log_file = open(eval_log_path, "w" if start_epoch == 0 else "a", encoding="utf-8")
    if start_epoch == 0:
        eval_log_file.write(
            "Per-epoch: train/val C-index (IPCW concordance; higher is better), 1y–5y landmark AUC, "
            "and auc_macro_mean (mean of numeric yearly AUCs). "
            "Full table: metrics CSV. Best weights: best_model_risk_prediction_id-<id>.pth; "
            "rolling: checkpoint_risk_latest_id_<id>.pth; end-of-run full state: "
            "checkpoint_risk_last_id_<id>.pth; last-epoch state_dict only: "
            "model_risk_prediction_training_id_<id>_last_epoch.pth\n\n"
        )
        eval_log_file.flush()

    alignment_loss_fn = nn.MSELoss()

    def _scalar_to_pct(v):
        if v == "NA" or (isinstance(v, str) and str(v).strip().upper() == "NA"):
            return "NA"
        try:
            return f"{float(v) * 100:.4f}"
        except (TypeError, ValueError):
            return str(v)

    def _fmt_auc_cell(v):
        if v == "NA" or (isinstance(v, str) and str(v).strip().upper() == "NA"):
            return "NA"
        try:
            return f"{float(v):.6f}"
        except (TypeError, ValueError):
            return str(v)

    def _fmt_macro_auc(m):
        try:
            x = float(m)
        except (TypeError, ValueError):
            return "NA"
        if x != x:  # NaN
            return "NA"
        return f"{x:.6f}"

    nb = device == "cuda"
    last_completed_epoch = start_epoch - 1

    # Training Loop
    try:
        epoch_iter = tqdm(
            range(start_epoch, num_epochs),
            initial=start_epoch,
            total=num_epochs,
            desc="Epoch",
        )
        for epoch in epoch_iter:
            epoch_wall_start = time.time()
            logger.info(
                f"Epoch {epoch}/{num_epochs - 1} START | "
                f"train_batches={len(train_loader)} | val_batches={len(valid_loader)}"
            )
            print(f"[INFO] Epoch {epoch}")
            logger.info(f"##### Epoch {epoch} #####")

            model_risk.train()
            train_running_risk_loss = 0.0
            predictions, event_times, event_observed = [], [], []
            counter = 0

            for idx, batch in enumerate(train_loader):
                counter += 1
                time_gap = batch["time_gap"].to(device, non_blocking=nb)
                target = batch["target"]
                target_prior = batch["target_prior"]
                y_mask = batch["y_mask"]
                y_mask_prior = batch["y_mask_prior"]
                event_times_batch = batch["event_times"].to(
                    device, dtype=torch.float32, non_blocking=nb
                )
                event_observed_batch = batch["event_observed"].to(
                    device, non_blocking=nb
                )

                with _cuda_autocast(device, use_amp):
                    outputs = forward_risk_model(
                        model_risk,
                        model_backend,
                        batch,
                        time_gap,
                        device,
                        nb,
                        aggl_forward=use_aggl_forward,
                    )
                risk_pred = outputs["risk_prediction"]

                if (
                    save_roi_visualizations
                    and use_aggl_forward
                    and epoch == start_epoch
                    and idx == 0
                ):
                    from src.utils.roi_visualization import save_aggl_roi_panel

                    _vd = os.path.join(out_dir, "roi_visualizations")
                    os.makedirs(_vd, exist_ok=True)
                    save_aggl_roi_panel(
                        current_image.detach(),
                        outputs["aligned_prior_image"].detach(),
                        outputs["hybrid_diff_map"].detach(),
                        top_k=int(model_risk.roi_top_k),
                        roi_size=int(model_risk.roi_size),
                        path=os.path.join(_vd, f"aggl_train_ep{epoch}_batch0.png"),
                        batch_index=0,
                    )

                risk_loss_fused = get_risk_loss_BCE(
                    risk_pred["pred_fused"].float(), target, y_mask
                )
                risk_loss_cur = get_risk_loss_BCE(
                    risk_pred["pred_cur"].float(), target, y_mask
                )
                risk_loss_pri = get_risk_loss_BCE(
                    risk_pred["pred_pri"].float(), target_prior, y_mask_prior
                )
                weighted_risk_loss = (
                    (risk_weight_fused * risk_loss_fused)
                    + (risk_weight_cur * risk_loss_cur)
                    + (risk_weight_pri * risk_loss_pri)
                )
                rank_loss = (
                    _pairwise_ranking_loss(
                        risk_pred["pred_fused"].float(),
                        event_times_batch,
                        event_observed_batch,
                        margin=rank_margin,
                    )
                    if rank_loss_weight > 0
                    else risk_pred["pred_fused"].new_zeros(())
                )
                risk_loss = (weighted_risk_loss + (rank_loss_weight * rank_loss)) / accumulation_steps

                train_running_risk_loss += risk_loss.detach().item() * accumulation_steps

                if use_amp and scaler is not None:
                    scaler.scale(risk_loss).backward()
                    if (idx + 1) % accumulation_steps == 0 or (idx + 1) == len(train_loader):
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                else:
                    risk_loss.backward()
                    if (idx + 1) % accumulation_steps == 0 or (idx + 1) == len(train_loader):
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                # Track metrics
                predictions.append(risk_pred["pred_fused"].detach().float().cpu().numpy())
                event_times.append(event_times_batch.cpu().numpy())
                event_observed.append(event_observed_batch.cpu().numpy())

            # Epoch metrics
            predictions = np.concatenate(predictions, axis=0)
            event_times = np.concatenate(event_times, axis=0)
            event_observed = np.concatenate(event_observed, axis=0)

            censoring_dist = get_censoring_dist(event_times, event_observed)
            c_index = concordance_index_ipcw(event_times, predictions, event_observed, censoring_dist)
            avg_train_loss = train_running_risk_loss / counter
            train_batches_done = counter
            train_phase_s = time.time() - epoch_wall_start
            logger.info(
                f"Epoch {epoch}/{num_epochs - 1} TRAIN_DONE | "
                f"train_risk_loss={avg_train_loss:.6f} | "
                f"c_index_train={float(c_index):.6f} | "
                f"batches={train_batches_done}/{len(train_loader)} | "
                f"elapsed_s={train_phase_s:.1f}"
            )

            if use_wandb:
                wandb.log({
                    "Training Risk Loss": avg_train_loss,
                    "Training C-index": c_index,
                    "epoch": epoch
                })

            print(f"Epoch {epoch} | Risk Loss: {avg_train_loss:.4f} | C-index: {c_index:.4f}")
            train_c_index_epoch = c_index

            ##################      Validation      ###################

            with torch.inference_mode():
                model_risk.eval()

                val_running_risk_loss = 0.0
                val_running_alignment_loss = 0.0
                predictions, event_times, event_observed = [], [], []
                counter = 0

                for idx, batch_val in enumerate(valid_loader):
                    counter += 1
                    time_gap_val = batch_val["time_gap"].to(device, non_blocking=nb)
                    event_times_batch = batch_val["event_times"].to(
                        device, dtype=torch.float32, non_blocking=nb
                    )
                    event_observed_batch = batch_val["event_observed"].to(
                        device, non_blocking=nb
                    )
                    target_val = batch_val["target"]
                    target_prior_val = batch_val["target_prior"]
                    y_mask_val = batch_val["y_mask"]
                    y_mask_val_prior = batch_val["y_mask_prior"]

                    with _cuda_autocast(device, use_amp):
                        outputs_val = forward_risk_model(
                            model_risk,
                            model_backend,
                            batch_val,
                            time_gap_val,
                            device,
                            nb,
                            aggl_forward=use_aggl_forward,
                        )

                    if model_backend == "single_view":
                        aligned_prior = outputs_val["aligned_prior_feature"]
                        current_features = outputs_val["current_feature"]
                        alignment_loss = alignment_loss_fn(
                            aligned_prior.float(), current_features.float()
                        )
                        val_running_alignment_loss += alignment_loss.item()

                    # Risk prediction losses (FP32; BCE not autocast-safe on FP16 logits)
                    risk_pred = outputs_val["risk_prediction"]
                    loss_fused = get_risk_loss_BCE(
                        risk_pred["pred_fused"].float(), target_val, y_mask_val
                    )
                    loss_cur = get_risk_loss_BCE(
                        risk_pred["pred_cur"].float(), target_val, y_mask_val
                    )
                    loss_pri = get_risk_loss_BCE(
                        risk_pred["pred_pri"].float(), target_prior_val, y_mask_val_prior
                    )
                    weighted_risk_loss = (
                        (risk_weight_fused * loss_fused)
                        + (risk_weight_cur * loss_cur)
                        + (risk_weight_pri * loss_pri)
                    )
                    rank_loss = (
                        _pairwise_ranking_loss(
                            risk_pred["pred_fused"].float(),
                            event_times_batch,
                            event_observed_batch,
                            margin=rank_margin,
                        )
                        if rank_loss_weight > 0
                        else risk_pred["pred_fused"].new_zeros(())
                    )
                    total_risk_loss = weighted_risk_loss + (rank_loss_weight * rank_loss)
                    val_running_risk_loss += total_risk_loss.item()

                    # Collect metrics
                    predictions.append(risk_pred["pred_fused"].cpu().numpy())
                    event_times.append(event_times_batch.cpu().numpy())
                    event_observed.append(event_observed_batch.cpu().numpy())

                # Compute validation metrics
                predictions = np.concatenate(predictions, axis=0)
                event_times = np.concatenate(event_times, axis=0)
                event_observed = np.concatenate(event_observed, axis=0)

                # AUCs
                auc_results = compute_auc_x_year_auc(predictions, event_times, event_observed)
                macro_auc_val = mean_yearly_auc(auc_results)
                for year, auc in auc_results.items():
                    if isinstance(auc, str):
                        print(f"Year {year + 1}: AUC = {auc}")
                    else:
                        print(f"Year {year + 1}: AUC = {auc:.4f}")
                    if use_wandb:
                        wandb.log({f"Year {year + 1} AUC": auc, "epoch": epoch})
                print(f"Macro mean AUC (1y–5y, numeric years only): {_fmt_macro_auc(macro_auc_val)}")
                if use_wandb:
                    wandb.log({"Validation macro mean AUC": macro_auc_val, "epoch": epoch})

                # C-index (censoring from validation labels)
                censoring_dist = get_censoring_dist(event_times, event_observed)
                c_index = concordance_index_ipcw(event_times, predictions, event_observed, censoring_dist)

                # Epoch loss averages
                avg_val_risk_loss = val_running_risk_loss / counter
                avg_val_align_loss = val_running_alignment_loss / counter
                val_batches_done = counter

                # LR schedule, early stopping, and best snapshot (best weights always saved on val improvement)
                stop_training = False
                if use_scheduler == "True":
                    scheduler.step(c_index)

                if c_index > best_c_index:
                    best_c_index = c_index
                    best_epoch = epoch
                    patience_counter = 0
                    best_model_path = os.path.join(out_dir, f"best_model_risk_prediction_id-{id}.pth")
                    torch.save(model_risk.state_dict(), best_model_path)
                    if checkpoint_slug:
                        slug_path = os.path.join(
                            out_dir, f"best_{checkpoint_slug}_id-{id}.pth"
                        )
                        torch.save(model_risk.state_dict(), slug_path)
                        logger.info(f"Also saved ablation checkpoint: {slug_path}")
                    meta_path = os.path.join(
                        out_dir, f"best_model_risk_prediction_id-{id}_metadata.json"
                    )
                    with open(meta_path, "w", encoding="utf-8") as mf:
                        json.dump(
                            {"best_epoch": int(epoch), "best_val_c_index": float(c_index)},
                            mf,
                            indent=2,
                        )
                    logger.info(
                        f"New best validation C-index {best_c_index:.6f} at epoch {epoch}; "
                        f"saved {os.path.basename(best_model_path)}"
                    )
                    print(
                        f"[INFO] New best val C-index {best_c_index:.6f} at epoch {epoch} "
                        f"-> {best_model_path}"
                    )
                elif use_scheduler == "True":
                    patience_counter += 1
                    if patience_counter >= patience:
                        early_stop_path = os.path.join(
                            out_dir, f"early_stopping_risk_prediction_id-{id}.pth"
                        )
                        torch.save(model_risk.state_dict(), early_stop_path)
                        print("Early stopping triggered.")
                        stop_training = True

                if use_wandb:
                    wandb.log({
                        "Validation Risk Loss": avg_val_risk_loss,
                        "Validation Alignment L2 Loss": avg_val_align_loss,
                        "Validation C-index": c_index,
                        "epoch": epoch
                    })

                pct_row = {
                    "epoch": epoch,
                    "train_risk_loss": f"{avg_train_loss:.6f}",
                    "val_risk_loss": f"{avg_val_risk_loss:.6f}",
                    "val_align_l2": f"{avg_val_align_loss:.6f}",
                    "c_index_train": f"{float(train_c_index_epoch):.6f}",
                    "c_index_val": f"{float(c_index):.6f}",
                    "c_index_train_pct": _scalar_to_pct(train_c_index_epoch),
                    "c_index_val_pct": _scalar_to_pct(c_index),
                    "auc_1y": _fmt_auc_cell(auc_results.get(0)),
                    "auc_2y": _fmt_auc_cell(auc_results.get(1)),
                    "auc_3y": _fmt_auc_cell(auc_results.get(2)),
                    "auc_4y": _fmt_auc_cell(auc_results.get(3)),
                    "auc_5y": _fmt_auc_cell(auc_results.get(4)),
                    "auc_macro_mean": _fmt_macro_auc(macro_auc_val),
                    "risk_model_type": risk_model_type,
                }
                metrics_writer.writerow(pct_row)
                metrics_csv_file.flush()
                last_completed_epoch = int(epoch)

                eval_summary = (
                    f"Epoch {epoch} | c_index_val(pct)={pct_row['c_index_val_pct']} | "
                    f"c_index_train(pct)={pct_row['c_index_train_pct']} | "
                    f"AUC1-5={pct_row['auc_1y']},{pct_row['auc_2y']},{pct_row['auc_3y']},"
                    f"{pct_row['auc_4y']},{pct_row['auc_5y']} | auc_macro_mean={pct_row['auc_macro_mean']}"
                )
                eval_log_file.write(eval_summary + "\n")
                eval_log_file.flush()
                logger.info(eval_summary)

                _save_risk_imgalign_full_checkpoint(
                    latest_ckpt_path,
                    model_risk,
                    optimizer,
                    scheduler,
                    scaler,
                    completed_epoch=epoch,
                    best_c_index=best_c_index,
                    best_epoch=best_epoch,
                    patience_counter=patience_counter,
                    run_id=id,
                    use_amp=use_amp,
                )

                logger.info(f"Validation Risk Loss: {avg_val_risk_loss:.4f}")
                logger.info(f"Validation Alignment L2 Loss: {avg_val_align_loss:.4f}")
                logger.info(f"Validation C-index: {c_index:.4f}")
                epoch_total_s = time.time() - epoch_wall_start
                logger.info(
                    f"Epoch {epoch}/{num_epochs - 1} COMPLETE | "
                    f"train_risk_loss={avg_train_loss:.6f} | "
                    f"val_risk_loss={avg_val_risk_loss:.6f} | "
                    f"val_align_l2={avg_val_align_loss:.6f} | "
                    f"c_index_val={float(c_index):.6f} | "
                    f"train_batches={train_batches_done}/{len(train_loader)} | "
                    f"val_batches={val_batches_done}/{len(valid_loader)} | "
                    f"elapsed_s={epoch_total_s:.1f}"
                )

                print(f"Epoch {epoch}")
                print(f"Validation Risk Loss: {avg_val_risk_loss:.4f}")
                print(f"Validation Alignment L2 Loss: {avg_val_align_loss:.4f}")
                print(f"Validation C-index: {c_index:.4f}")

                if stop_training:
                    break

        last_ckpt_path = os.path.join(out_dir, f"checkpoint_risk_last_id_{id}.pth")
        _save_risk_imgalign_full_checkpoint(
            last_ckpt_path,
            model_risk,
            optimizer,
            scheduler,
            scaler,
            completed_epoch=last_completed_epoch,
            best_c_index=best_c_index,
            best_epoch=best_epoch,
            patience_counter=patience_counter,
            run_id=id,
            use_amp=use_amp,
        )
        logger.info(
            f"End-of-training full checkpoint (optimizer/scheduler/scaler/metrics state): "
            f"{last_ckpt_path} | completed_epoch={last_completed_epoch}"
        )
        print(f"[INFO] Saved end-of-run checkpoint: {last_ckpt_path}")
    finally:
        metrics_csv_file.close()
        eval_log_file.close()

    ############## Training Summary & Final Save ##############
    end_time = time.time()
    total_time = end_time - start_time
    print(f"[INFO] Total training time: {total_time:.2f}s")
    logger.info(f"Total training time: {total_time:.2f}s")

    print("[INFO] Saving final model...")
    torch.save(model_risk.state_dict(), path_model)

    if use_wandb:
        artifact = wandb.Artifact("model", type="model")
        artifact.add_file(path_model)
        wandb.log_artifact(artifact)
        wandb.finish()
