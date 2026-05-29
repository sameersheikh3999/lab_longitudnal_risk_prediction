"""
Build ImgAlign risk models from RiskAblationConfig.

Keeps legacy AGGL thesis path when risk_model_type requests it and multiview is off.
"""

from __future__ import annotations

from src.models.alignment_guided_global_local_risk_net import AlignmentGuidedGlobalLocalRiskNet
from src.models.model_combined_alignment_risk import (
    CombinedImgAlignmentRiskModel,
    CombinedImgAlignmentRiskModel_downsample_img_deformation_field,
)
from src.models.multiview_bilateral_risk import MultiViewBilateralRiskModel
from src.risk.risk_ablation_config import RiskAblationConfig
from src.risk.risk_aggl_presets import AGGL_FORWARD_TYPES, AGGL_PRESETS, parse_aggl_tri_state


def build_imgalign_risk_model(
    cfg: RiskAblationConfig,
    registration_model,
    *,
    num_years: int = 5,
    use_img_feat_alignment: bool = False,
    roi_kwargs: dict | None = None,
    aggl_kwargs: dict | None = None,
):
    """
    Instantiate the risk head for frozen MammoRegNet ImgAlign training.

    Returns:
        (model, backend) where backend is 'multiview' | 'single_view' | 'aggl'
    """
    roi_kwargs = dict(roi_kwargs or {})

    if cfg.use_multiview:
        model = MultiViewBilateralRiskModel(
            registration_model=registration_model,
            num_years=num_years,
            use_bilateral_asymmetry=cfg.use_bilateral_asymmetry,
            use_density=cfg.use_density,
            use_roi_branch=cfg.use_roi_branch,
            roi_topk=int(roi_kwargs.get("roi_topk", 3)),
            roi_patch_size=int(roi_kwargs.get("roi_patch_size", 64)),
            roi_from_feature=bool(roi_kwargs.get("roi_from_feature", False)),
            diff_map_normalize=str(roi_kwargs.get("diff_map_normalize", "zscore")),
            roi_aggregation=str(roi_kwargs.get("roi_aggregation", "attention")),
            roi_importance_mode=str(roi_kwargs.get("roi_importance_mode", "diff_abs_mean")),
            roi_pair_encoding=str(roi_kwargs.get("roi_pair_encoding", "mean")),
            roi_time_conditioning=bool(roi_kwargs.get("roi_time_conditioning", False)),
        )
        return model, "multiview"

    aggl_kwargs = aggl_kwargs or {}
    risk_model_type = cfg.risk_model_type
    if risk_model_type in AGGL_FORWARD_TYPES:
        preset = AGGL_PRESETS[risk_model_type]
        use_roi_m = parse_aggl_tri_state(
            aggl_kwargs.get("aggl_use_roi", "auto"), preset["use_roi"]
        )
        use_asym_m = parse_aggl_tri_state(
            aggl_kwargs.get("aggl_use_asymmetry", "auto"), preset["use_asymmetry"]
        )
        use_td_m = parse_aggl_tri_state(
            aggl_kwargs.get("aggl_use_timedecay", "auto"), preset["use_timedecay"]
        )
        model = AlignmentGuidedGlobalLocalRiskNet(
            registration_model=registration_model,
            num_years=num_years,
            use_roi=use_roi_m,
            use_asymmetry=use_asym_m,
            use_timedecay=use_td_m,
            roi_top_k=int(aggl_kwargs.get("aggl_roi_top_k", 4)),
            roi_size=int(aggl_kwargs.get("aggl_roi_size", 224)),
            lambda_pixel=float(aggl_kwargs.get("aggl_lambda_pixel", 1.0)),
            lambda_feature=float(aggl_kwargs.get("aggl_lambda_feature", 0.0)),
            time_decay_gamma=float(aggl_kwargs.get("aggl_time_decay_gamma", 0.5)),
            local_encoder_type=str(aggl_kwargs.get("aggl_local_encoder_type", "resnet18")),
            roi_pooling=str(aggl_kwargs.get("aggl_roi_pooling", "attention")),
        )
        return model, "aggl"

    roi_kwargs["use_roi_branch"] = cfg.use_roi_branch
    if use_img_feat_alignment:
        model = CombinedImgAlignmentRiskModel_downsample_img_deformation_field(
            num_years=num_years,
            registration_model=registration_model,
            **roi_kwargs,
        )
    else:
        model = CombinedImgAlignmentRiskModel(
            num_years=num_years,
            registration_model=registration_model,
            **roi_kwargs,
        )
    return model, "single_view"
