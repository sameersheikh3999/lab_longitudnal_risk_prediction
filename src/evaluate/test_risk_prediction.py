import time

import torch
import torch.nn.functional as F

from src.models.MammoRegNet import MammoRegNet
from src.models.model_combined_alignment_risk import (
    CombinedAlignmentRiskModel,
    RiskModelNoAlignment,
)
from src.risk.risk_ablation_config import RiskAblationConfig
from src.risk.risk_forward import forward_risk_model
from src.risk.risk_model_factory import build_imgalign_risk_model
from src.risk.risk_aggl_presets import AGGL_FORWARD_TYPES
from src.utils.c_index import *
from src.utils.utils import *


def test_jointly_feat_alignment_risk(
    test_loader,
    device,
    path_model,
    out_dir,
    path_logger,
    no_feat_Alignment,
):
    """
    Evaluate a risk prediction model (with or without feature alignment) on the test set.

    Args:
        test_loader: DataLoader for the test dataset.
        device: CUDA or CPU device.
        path_model: Path to the saved model.
        out_dir: Directory to store deformation field visualizations.
        path_logger: Path for the log file.
        no_feat_Alignment: "True" to disable feature alignment.

    Returns:
        Dictionary of evaluation metrics including C-index, AUC, NJD.
    """
    logger = create_logger(path_logger)
    print("[INFO] Loading trained risk model...")

    model_cls = RiskModelNoAlignment if no_feat_Alignment == "True" else CombinedAlignmentRiskModel
    model_risk = model_cls(num_years=5)
    model_risk.load_state_dict(torch.load(path_model, map_location=device))
    model_risk.to(device).eval()

    print("[INFO] Evaluating on test dataset...")

    predictions, event_times, event_observed, density_categories = [], [], [], []
    njd_values, test_running_njd_value = [], 0.0
    counter = 0

    with torch.inference_mode():
        for batch in test_loader:
            torch.cuda.empty_cache()

            img_curr = batch["current_image"].to(device, dtype=torch.float32)
            img_prev = batch["previous_image"].to(device, dtype=torch.float32)
            time_gap = batch["time_gap"].to(device)
            event_time = batch["event_times"].to(device, dtype=torch.float32)
            event_obs = batch["event_observed"].to(device, dtype=torch.float32)
            density = batch["density"]

            output = model_risk(img_curr, img_prev, time_gap)
            risk_pred = output["risk_prediction"]["pred_fused"]

            predictions.append(risk_pred.cpu().numpy())
            event_times.append(event_time.cpu().numpy())
            event_observed.append(event_obs.cpu().numpy())
            density_categories.append(density)

            flow = output["deformation_field"]

            for i in range(flow.size(0)):
                counter += 1
                flow_np = flow[i].unsqueeze(0).detach().cpu().permute(0, 2, 3, 1).numpy()
                njd = NJD_percentage(flow_np)
                jac_det = NJD().get_Ja(flow_np)

                njd_values.append(njd.item())
                test_running_njd_value += njd.item()

                plot_deformation_field(
                    batch["current_image_id"][i],
                    batch["previous_image_id"][i],
                    njd,
                    out_dir,
                    flow_np.squeeze(),
                    jac_det,
                )

    print("[INFO] Calculating metrics...")

    predictions = np.concatenate(predictions, axis=0)
    event_times = np.concatenate(event_times, axis=0)
    event_observed = np.concatenate(event_observed, axis=0)
    density_categories = np.concatenate(density_categories, axis=0)

    censoring_dist = get_censoring_dist(event_times, event_observed)

    mean_c_index, c_index_ci = bootstrap_c_index(event_times, predictions, event_observed, censoring_dist)

    auc_summary = bootstrap_auc(event_times, predictions, event_observed)
    auc_by_density = bootstrap_auc_by_density(event_times, predictions, event_observed, density_categories)
    c_index_by_density = bootstrap_c_index_by_density(
        event_times, predictions, event_observed, density_categories, censoring_dist
    )

    auc_formatted = {
        f"{year}": {"Mean": mean_auc, "95% CI": ci}
        for year, (mean_auc, ci) in auc_summary.items()
    }

    mean_njd = test_running_njd_value / counter
    njd_ci = bootstrap_confidence_interval(np.array(njd_values))

    results = {
        "C-index": {"Mean": mean_c_index, "95% CI": c_index_ci},
        "Yearly AUCs": auc_formatted,
        "AUC by density categories": auc_by_density,
        "C index by density categories": c_index_by_density,
        "NJD": {"Mean": mean_njd, "95% CI": njd_ci},
    }

    logger.info(f"[RESULTS] Evaluation Summary:\n{results}")
    print({"Results": results})

    return results


def test_img_alignment_risk_pred_combined_train(
    test_loader,
    device,
    path_model,
    out_dir,
    path_logger,
    use_img_feat_alignment,
    dataset,
    path_registration_ckpt=None,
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
    risk_model_type="classic",
    aggl_roi_top_k=4,
    aggl_roi_size=224,
    aggl_lambda_pixel=1.0,
    aggl_lambda_feature=0.0,
    aggl_time_decay_gamma=0.5,
    aggl_local_encoder_type="resnet18",
    aggl_roi_pooling="attention",
    aggl_use_roi="auto",
    aggl_use_asymmetry="auto",
    aggl_use_timedecay="auto",
    save_deformation_plots: bool = True,
    ablation_cfg: RiskAblationConfig | None = None,
    use_multiview_bilateral: bool = False,
    use_bilateral_asymmetry: bool = True,
    use_density: bool = False,
):
    """Evaluate ImgAlign risk; ablation flags must match training (see config.json in run dir)."""
    logger = create_logger(path_logger)
    if ablation_cfg is None:
        ablation_cfg = RiskAblationConfig(
            use_roi_branch=use_roi_branch == "True",
            use_multiview=use_multiview_bilateral,
            use_bilateral_asymmetry=use_bilateral_asymmetry,
            use_density=use_density,
            risk_model_type=risk_model_type,
            dataset=dataset,
        )
        ablation_cfg.validate()

    for line in ablation_cfg.log_lines():
        print(line)
        logger.info(line)

    print("[INFO] Loading trained registration and risk models...")
    use_aggl = risk_model_type in AGGL_FORWARD_TYPES and not ablation_cfg.use_multiview
    nb = device == "cuda"

    model_reg = MammoRegNet()
    if path_registration_ckpt:
        path_reg = path_registration_ckpt
    elif dataset == "CSAW":
        path_reg = "/storage/CsawCC/NICE-Trans_train_results/model_registration_training_id_125_last_epoch.pth"
    else:
        path_reg = "/storage/EMBED/NICE-Trans_train_results_embed/model_registration_training_id_2_last_epoch.pth"
    try:
        reg_sd = torch.load(path_reg, map_location=device, weights_only=False)
    except TypeError:
        reg_sd = torch.load(path_reg, map_location=device)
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

    try:
        sd = torch.load(path_model, map_location=device, weights_only=False)
    except TypeError:
        sd = torch.load(path_model, map_location=device)

    if ablation_cfg.use_multiview or use_aggl or ablation_cfg.use_roi_branch:
        try:
            model_risk.load_state_dict(sd, strict=True)
        except RuntimeError as e:
            print(f"[WARN] load_state_dict strict=True failed ({e!s}); retrying strict=False.")
            model_risk.load_state_dict(sd, strict=False)
    else:
        model_risk.load_state_dict(sd, strict=True)
    model_risk.to(device).eval()

    print("[INFO] Evaluating on test dataset...")

    predictions, event_times, event_observed, density_categories = [], [], [], []
    njd_values, test_running_njd_value, counter = [], 0.0, 0
    fwd_time_total = 0.0
    n_fwd_batches = 0
    if nb:
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for batch in test_loader:
            time_gap = batch["time_gap"].to(device, non_blocking=nb)

            t0 = time.perf_counter()
            outputs = forward_risk_model(
                model_risk,
                model_backend,
                batch,
                time_gap,
                device,
                nb,
                aggl_forward=use_aggl,
            )
            if nb:
                torch.cuda.synchronize()
            fwd_time_total += time.perf_counter() - t0
            n_fwd_batches += 1

            risk_pred = outputs["risk_prediction"]["pred_fused"]
            predictions.append(risk_pred.cpu().numpy())
            event_observed.append(batch["event_observed"].cpu().numpy())
            event_times.append(batch["event_times"].cpu().numpy())
            density_categories.append(batch["density"])

            if model_backend == "single_view" and "deformation_field" in outputs:
                deformation_field = outputs["deformation_field"]
                for i in range(deformation_field.shape[0]):
                    counter += 1
                    df_ds = F.interpolate(
                        deformation_field[i].unsqueeze(0),
                        size=(32, 16),
                        mode="bilinear",
                        align_corners=True,
                    ).detach().cpu()
                    df_ds[0, 0, :, :] *= (16 / 512)
                    df_ds[0, 1, :, :] *= (32 / 1024)
                    df_ds = df_ds.permute(0, 2, 3, 1).numpy()

                    njd = NJD_percentage(df_ds)
                    jac_det = NJD().get_Ja(df_ds)
                    test_running_njd_value += njd
                    njd_values.append(njd)

                    if save_deformation_plots:
                        plot_deformation_field(
                            batch["current_image_id"][i],
                            batch["previous_image_id"][i],
                            njd,
                            out_dir,
                            df_ds.squeeze(),
                            jac_det,
                        )

            del outputs

    print("[INFO] Computing evaluation metrics...")
    if counter > 0:
        njd_test = test_running_njd_value / counter
        njd_ci = bootstrap_confidence_interval(np.array(njd_values))
    else:
        njd_test = float("nan")
        njd_ci = (float("nan"), float("nan"))

    predictions = np.concatenate(predictions, axis=0)
    event_times = np.concatenate(event_times, axis=0)
    event_observed = np.concatenate(event_observed, axis=0)
    density_categories = np.concatenate(density_categories, axis=0)

    censoring_dist = get_censoring_dist(event_times, event_observed)
    mean_c_index, c_index_ci = bootstrap_c_index(event_times, predictions, event_observed, censoring_dist)
    auc_summary = bootstrap_auc(event_times, predictions, event_observed)
    auc_by_density = bootstrap_auc_by_density(event_times, predictions, event_observed, density_categories)
    c_index_by_density = bootstrap_c_index_by_density(
        event_times, predictions, event_observed, density_categories, censoring_dist
    )

    auc_bootstrap_formatted = {
        f"{year}": {"Mean": mean_auc, "95% CI": ci}
        for year, (mean_auc, ci) in auc_summary.items()
    }

    peak_mb = None
    if nb:
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0**2))

    results = {
        "risk_model_type": risk_model_type,
        "ablation": ablation_cfg.to_dict(),
        "experiment_slug": ablation_cfg.experiment_slug,
        "C-index": {"Mean": mean_c_index, "95% CI": c_index_ci},
        "Yearly AUCs": auc_bootstrap_formatted,
        "AUC by density categories": auc_by_density,
        "C index by density categories": c_index_by_density,
        "NJD": {"Mean": njd_test, "95% CI": njd_ci},
        "inference": {
            "mean_forward_seconds_per_batch": fwd_time_total / max(n_fwd_batches, 1),
            "num_batches": n_fwd_batches,
            "peak_gpu_memory_mb": peak_mb,
        },
        "Yearly AUC numeric means": {
            str(y): float(v["Mean"])
            for y, v in auc_bootstrap_formatted.items()
            if isinstance(v.get("Mean"), (float, int))
        },
    }

    logger.info(f"[RESULTS] Evaluation Summary:\n{results}")
    print({"Results": results})
    return results
