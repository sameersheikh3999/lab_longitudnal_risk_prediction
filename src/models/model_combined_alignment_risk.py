import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.model_feat_alignment import (FeatureAlignmentModel,
                                             ResNet18Encoder,
                                             SpatialTransformerBlock)
from src.models.model_risk_prediction import (
    TemporalRiskPredictionWithCumulativeProbLayer,
    TemporalRiskPredictionWithCumulativeProbLayer_no_alignment,
    TemporalRiskPredictionWithCumulativeProbLayerROIBranch,
)
from src.models.temporal_diff_roi import (
    RoiAggregator,
    run_roi_feature_branch,
    run_roi_image_branch,
)

class CombinedAlignmentRiskModel(nn.Module):
    def __init__(self, in_channels=512, num_years=5):
        """
        Model combining feature alignment with temporal risk prediction.
        """
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.alignment = FeatureAlignmentModel(in_channels)
        self.risk_head = TemporalRiskPredictionWithCumulativeProbLayer(num_years)

    def forward(self, img_cur, img_pri, time_gap):
        # Ensure inputs are 3-channel
        img_cur = self._expand_channels(img_cur)
        img_pri = self._expand_channels(img_pri)

        # Encode current and prior images
        fcur = self.encoder(img_cur)
        fpri = self.encoder(img_pri)

        # Align features
        alignment_out = self.alignment(fcur, fpri)

        # Risk prediction
        risk_out = self.risk_head(
            alignment_out["current_features"],
            alignment_out["prior_feature_before_alignment"],
            alignment_out["aligned_prior"],
            alignment_out["differential_feature"],
            time_gap,
        )

        return {
            "risk_prediction": risk_out,
            "deformation_field": alignment_out["deformation_field"],
            "aligned_prior_feature": alignment_out["aligned_prior"],
            "prior_feature_before_alignment": alignment_out["prior_feature_before_alignment"],
            "current_feature": alignment_out["current_features"],
            "diff_feature": alignment_out["differential_feature"],
        }

    @staticmethod
    def _expand_channels(img):
        return img if img.shape[1] == 3 else img.repeat(1, 3, 1, 1)


class RiskModelNoAlignment(nn.Module):
    def __init__(self, in_channels=512, num_years=5):
        """
        Baseline model without alignment module.
        """
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.risk_head = TemporalRiskPredictionWithCumulativeProbLayer_no_alignment(num_years)

    def forward(self, img_cur, img_pri, time_gap):
        # Ensure inputs are 3-channel
        img_cur = self._expand_channels(img_cur)
        img_pri = self._expand_channels(img_pri)

        # Encode both images
        fcur = self.encoder(img_cur)
        fpri = self.encoder(img_pri)

        # Predict risk
        risk_out = self.risk_head(fcur, fpri, time_gap)

        return {
            "risk_prediction": risk_out
        }

    @staticmethod
    def _expand_channels(img):
        return img if img.shape[1] == 3 else img.repeat(1, 3, 1, 1)


class CombinedImgAlignmentRiskModel(nn.Module):
    def __init__(
        self,
        num_years=5,
        registration_model=None,
        use_roi_branch: bool = False,
        roi_topk: int = 3,
        roi_patch_size: int = 64,
        roi_from_feature: bool = False,
        diff_map_normalize: str = "zscore",
        roi_aggregation: str = "attention",
        roi_fused_mlp: bool = True,
        roi_importance_mode: str = "diff_abs_mean",
        roi_pair_encoding: str = "mean",
        roi_time_conditioning: bool = False,
    ):
        """
        Combined model for image-based alignment and temporal risk prediction.

        Args:
            num_years (int): Number of years for risk prediction.
            registration_model (nn.Module): Pretrained image registration model.
            use_roi_branch: If True, use temporal-difference top-K ROIs and 4×512 fused head;
                if False, keep the original abs(normalized) spatial-difference + 3×512 fused head.
            roi_topk: Number of spatial ROIs to pool (3 or 5 recommended).
            roi_patch_size: Square patch side in **pixels (images)** or **grid cells (feature maps)**
                depending on `roi_from_feature`.
            roi_from_feature: If True, define importance and extract patches on encoder feature maps
                (3-channel projection 512→3 before the shared ResNet). If False, use current vs
                warped-prior **images** for top-K and patch encoding.
            diff_map_normalize: 'zscore', 'minmax', or 'none' for the temporal-difference map
                (also used to drive ROI salience).
            roi_aggregation: 'mean' or 'attention' over K ROIs.
            roi_fused_mlp: If True, apply a 2048→2048 ReLU+dropout MLP on the fused vector (ROI head).
            roi_importance_mode: ``diff_abs_mean`` | ``diff_sq_mean`` | ``diff_times_structure`` — salience map for top-K.
            roi_pair_encoding: ``mean`` (baseline) or ``delta_cat`` — fuse patch embeddings before K pooling.
            roi_time_conditioning: If True, FiLM-style modulation of pooled ROI vector from ``time_gap``.
        """
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.use_roi_branch = use_roi_branch
        self.roi_topk = roi_topk
        self.roi_patch_size = roi_patch_size
        self.roi_from_feature = roi_from_feature
        self.diff_map_normalize = diff_map_normalize
        self.roi_importance_mode = roi_importance_mode
        self.roi_pair_encoding = roi_pair_encoding
        self.roi_time_conditioning = roi_time_conditioning
        if use_roi_branch:
            self.risk_head = TemporalRiskPredictionWithCumulativeProbLayerROIBranch(
                num_years, fused_mlp=roi_fused_mlp
            )
            self.roi_aggregator = RoiAggregator(
                512,
                mode=roi_aggregation,
                pair_encoding=roi_pair_encoding,
                time_conditioning=roi_time_conditioning,
            )
            self.feat2rgb = nn.Conv2d(512, 3, kernel_size=1) if roi_from_feature else None
        else:
            self.risk_head = TemporalRiskPredictionWithCumulativeProbLayer(num_years)
            self.roi_aggregator = None
            self.feat2rgb = None

        # Set up pretrained registration model
        self.registration_model = registration_model
        if self.registration_model is not None:
            self.registration_model.eval()
            for param in self.registration_model.parameters():
                param.requires_grad = False

    def forward(self, img_cur, img_pri, time_gap):
        # Step 1: Apply image registration to align prior image
        with torch.no_grad():
            reg_outputs = self.registration_model(img_cur, img_pri)
            warped_pri_img = reg_outputs[0]          # Affine + deformable aligned image
            deformation_field = reg_outputs[1]       # Displacement field

        # Step 2: Ensure inputs are 3-channel
        img_cur = self._expand_channels(img_cur)
        img_pri = self._expand_channels(img_pri)
        warped_pri_img = self._expand_channels(warped_pri_img)

        # Step 3: Extract features
        f_cur = self.encoder(img_cur)
        f_pri = self.encoder(img_pri)
        f_pri_aligned = self.encoder(warped_pri_img)

        # Step 4: Baseline abs(normalized) spatial diff (kept for logging / no-ROI head)
        f_cur_norm = self._normalize_features(f_cur)
        f_pri_aligned_norm = self._normalize_features(f_pri_aligned)
        f_diff = torch.abs(f_cur_norm - f_pri_aligned_norm)
        f_diff_global_map = f_cur - f_pri_aligned

        # Step 5: Risk (FP32, autocast off) — BCE requires stable fused logits in (0, 1) range.
        tg = time_gap.float() if time_gap.dtype not in (torch.float32, torch.float64) else time_gap
        if self.use_roi_branch:
            if self.roi_from_feature:
                assert self.feat2rgb is not None
                f_roi = run_roi_feature_branch(
                    self.encoder,
                    self.feat2rgb,
                    f_cur,
                    f_pri_aligned,
                    self.roi_aggregator,
                    self.roi_topk,
                    self.roi_patch_size,
                    self.diff_map_normalize,
                    self.roi_importance_mode,
                    tg,
                )
            else:
                f_roi = run_roi_image_branch(
                    self.encoder,
                    img_cur,
                    warped_pri_img,
                    self.roi_aggregator,
                    self.roi_topk,
                    self.roi_patch_size,
                    self.diff_map_normalize,
                    self.roi_importance_mode,
                    tg,
                )
            if f_cur.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    risk_pred = self.risk_head(
                        f_cur.float(),
                        f_pri.float(),
                        f_pri_aligned.float(),
                        f_diff_global_map.float(),
                        f_roi.float(),
                        tg,
                    )
            else:
                risk_pred = self.risk_head(
                    f_cur.float(),
                    f_pri.float(),
                    f_pri_aligned.float(),
                    f_diff_global_map.float(),
                    f_roi.float(),
                    tg,
                )
        else:
            if f_cur.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    risk_pred = self.risk_head(
                        f_cur.float(), f_pri.float(), f_pri_aligned.float(), f_diff.float(), tg
                    )
            else:
                risk_pred = self.risk_head(
                    f_cur.float(), f_pri.float(), f_pri_aligned.float(), f_diff.float(), tg
                )

        return {
            "risk_prediction": risk_pred,
            "deformation_field": deformation_field,
            "aligned_prior_feature": f_pri_aligned,
            "prior_feature_before_alignment": f_pri,
            "current_feature": f_cur,
            "diff_feature": f_diff,
            "temporal_diff_global_map": f_diff_global_map,
            "f_roi_aggregated": f_roi if self.use_roi_branch else None,
        }

    @staticmethod
    def _expand_channels(img):
        """Ensure the image has 3 channels by repeating if necessary."""
        return img if img.shape[1] == 3 else img.repeat(1, 3, 1, 1)

    @staticmethod
    def _normalize_features(feat):
        """Normalize features across spatial dimensions."""
        mean = feat.mean(dim=(2, 3), keepdim=True)
        std = feat.std(dim=(2, 3), keepdim=True) + 1e-6
        return (feat - mean) / std


class CombinedImgAlignmentRiskModel_downsample_img_deformation_field(nn.Module):
    def __init__(
        self,
        num_years=5,
        registration_model=None,
        use_roi_branch: bool = False,
        roi_topk: int = 3,
        roi_patch_size: int = 64,
        roi_from_feature: bool = False,
        diff_map_normalize: str = "zscore",
        roi_aggregation: str = "attention",
        roi_fused_mlp: bool = True,
        roi_importance_mode: str = "diff_abs_mean",
        roi_pair_encoding: str = "mean",
        roi_time_conditioning: bool = False,
    ):
        """
        As CombinedImgAlignmentRiskModel, but prior alignment uses the deformation field on
        features (bilinear) instead of re-encoding a warped image. `use_roi_branch` and ROI
        settings match the other image-alignment class.
        """
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.registration_model = registration_model
        self.feat_transformer = SpatialTransformerBlock(mode="bilinear")
        self.use_roi_branch = use_roi_branch
        self.roi_topk = roi_topk
        self.roi_patch_size = roi_patch_size
        self.roi_from_feature = roi_from_feature
        self.diff_map_normalize = diff_map_normalize
        self.roi_importance_mode = roi_importance_mode
        self.roi_pair_encoding = roi_pair_encoding
        self.roi_time_conditioning = roi_time_conditioning
        if use_roi_branch:
            self.risk_head = TemporalRiskPredictionWithCumulativeProbLayerROIBranch(
                num_years, fused_mlp=roi_fused_mlp
            )
            self.roi_aggregator = RoiAggregator(
                512,
                mode=roi_aggregation,
                pair_encoding=roi_pair_encoding,
                time_conditioning=roi_time_conditioning,
            )
            self.feat2rgb = nn.Conv2d(512, 3, kernel_size=1) if roi_from_feature else None
        else:
            self.risk_head = TemporalRiskPredictionWithCumulativeProbLayer(num_years)
            self.roi_aggregator = None
            self.feat2rgb = None

        if self.registration_model is not None:
            self.registration_model.eval()
            for param in self.registration_model.parameters():
                param.requires_grad = False

    def forward(self, img_cur, img_pri, time_gap):
        with torch.no_grad():
            warped_img, deformation_field = self.registration_model(img_cur, img_pri)

        img_cur = self._expand_channels(img_cur)
        img_pri = self._expand_channels(img_pri)
        warped_img = self._expand_channels(warped_img)

        f_cur = self.encoder(img_cur)
        f_pri = self.encoder(img_pri)

        deformation_field_ds = F.interpolate(
            deformation_field.detach(),
            size=f_cur.shape[2:],
            mode="bilinear",
            align_corners=True
        )
        scale_y = f_cur.shape[2] / img_cur.shape[2]
        scale_x = f_cur.shape[3] / img_cur.shape[3]
        deformation_field_ds[:, 0, :, :] *= scale_x
        deformation_field_ds[:, 1, :, :] *= scale_y
        deformation_field_ds = deformation_field_ds.to(f_cur.device)

        f_pri_aligned = self.feat_transformer(f_pri, deformation_field_ds)

        f_cur_norm = self._normalize_features(f_cur)
        f_pri_aligned_norm = self._normalize_features(f_pri_aligned)
        f_diff = torch.abs(f_cur_norm - f_pri_aligned_norm)
        f_diff_global_map = f_cur - f_pri_aligned

        tg = time_gap.float() if time_gap.dtype not in (torch.float32, torch.float64) else time_gap
        if self.use_roi_branch:
            if self.roi_from_feature:
                assert self.feat2rgb is not None
                f_roi = run_roi_feature_branch(
                    self.encoder,
                    self.feat2rgb,
                    f_cur,
                    f_pri_aligned,
                    self.roi_aggregator,
                    self.roi_topk,
                    self.roi_patch_size,
                    self.diff_map_normalize,
                    self.roi_importance_mode,
                    tg,
                )
            else:
                f_roi = run_roi_image_branch(
                    self.encoder,
                    img_cur,
                    warped_img,
                    self.roi_aggregator,
                    self.roi_topk,
                    self.roi_patch_size,
                    self.diff_map_normalize,
                    self.roi_importance_mode,
                    tg,
                )
            if f_cur.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    risk_pred = self.risk_head(
                        f_cur.float(),
                        f_pri.float(),
                        f_pri_aligned.float(),
                        f_diff_global_map.float(),
                        f_roi.float(),
                        tg,
                    )
            else:
                risk_pred = self.risk_head(
                    f_cur.float(),
                    f_pri.float(),
                    f_pri_aligned.float(),
                    f_diff_global_map.float(),
                    f_roi.float(),
                    tg,
                )
        else:
            if f_cur.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    risk_pred = self.risk_head(
                        f_cur.float(), f_pri.float(), f_pri_aligned.float(), f_diff.float(), tg
                    )
            else:
                risk_pred = self.risk_head(
                    f_cur.float(), f_pri.float(), f_pri_aligned.float(), f_diff.float(), tg
                )

        return {
            "risk_prediction": risk_pred,
            "deformation_field": deformation_field,
            "aligned_prior_feature": f_pri_aligned,
            "prior_feature_before_alignment": f_pri,
            "current_feature": f_cur,
            "diff_feature": f_diff,
            "temporal_diff_global_map": f_diff_global_map,
            "f_roi_aggregated": f_roi if self.use_roi_branch else None,
        }

    @staticmethod
    def _expand_channels(img):
        """Ensure input has 3 channels."""
        return img if img.shape[1] == 3 else img.repeat(1, 3, 1, 1)

    @staticmethod
    def _normalize_features(feat):
        """Normalize feature map across spatial dimensions."""
        mean = feat.mean(dim=(2, 3), keepdim=True)
        std = feat.std(dim=(2, 3), keepdim=True) + 1e-6
        return (feat - mean) / std
