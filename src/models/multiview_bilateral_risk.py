"""
Multi-view + bilateral longitudinal risk model on frozen MammoRegNet alignment.

Ablation modes (via constructor flags):
  - view fusion only: use_bilateral_asymmetry=False, use_density=False
  - + bilateral asymmetry: use_bilateral_asymmetry=True
  - + density: use_density=True
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.model_feat_alignment import ResNet18Encoder
from src.models.model_risk_prediction import CumulativeProbabilityLayer

VIEW_KEYS = ("L_CC", "L_MLO", "R_CC", "R_MLO")
LEFT_VIEWS = ("L_CC", "L_MLO")
RIGHT_VIEWS = ("R_CC", "R_MLO")


def _expand_channels(img):
    # [B, 1, H, W] -> [B, 3, H, W] for ResNet-18
    return img if img.shape[1] == 3 else img.repeat(1, 3, 1, 1)


def _pool_features(feat_map):
    # [B, 512, H', W'] -> [B, 512]
    return F.adaptive_avg_pool2d(feat_map, 1).flatten(1)


class ViewLevelLongitudinalEncoder(nn.Module):
    """
    Per-view: frozen MammoRegNet align prior->current, shared ResNet encoder,
    fuse (f_cur, f_pri_aligned, f_diff) -> f_view [B, feat_dim].
    """

    def __init__(self, registration_model, shared_encoder, feat_dim=512):
        super().__init__()
        self.registration_model = registration_model
        self.encoder = shared_encoder
        # Input: concat 3 x 512 pooled vectors -> feat_dim
        self.view_fusion = nn.Sequential(
            nn.Linear(feat_dim * 3, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, img_cur, img_pri, return_alignment_tensors=False):
        # img_cur, img_pri: [B, 1, H, W]
        with torch.no_grad():
            reg_out = self.registration_model(img_cur, img_pri)
            img_pri_aligned = reg_out[0]

        img_cur_3 = _expand_channels(img_cur)
        img_pri_aligned_3 = _expand_channels(img_pri_aligned)

        f_cur = self.encoder(img_cur_3)
        f_pri_aligned = self.encoder(img_pri_aligned_3)

        f_cur_v = _pool_features(f_cur)
        f_pri_v = _pool_features(f_pri_aligned)
        f_diff = f_cur_v - f_pri_v

        fused = self.view_fusion(torch.cat([f_cur_v, f_pri_v, f_diff], dim=1))
        if return_alignment_tensors:
            return fused, img_pri_aligned, img_cur_3, img_pri_aligned_3
        return fused, img_pri_aligned


class MaskedViewFusion(nn.Module):
    """
    Fuse multiple view-level vectors with per-view binary masks.
    Returns [B, feat_dim]; zero if all masks are 0.
    """

    def __init__(self, feat_dim=512, hidden=256):
        super().__init__()
        self.feat_dim = feat_dim
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, view_feats, view_masks):
        """
        view_feats: list of [B, feat_dim]
        view_masks: list of [B] or [B, 1] in {0, 1}
        """
        if not view_feats:
            b = view_masks[0].shape[0] if view_masks else 1
            dev = view_masks[0].device if view_masks else "cpu"
            return torch.zeros(b, self.feat_dim, device=dev)

        stacked = torch.stack(view_feats, dim=1)
        masks = torch.stack(
            [m.view(-1, 1).float() for m in view_masks], dim=1
        )
        logits = self.gate(stacked).squeeze(-1)
        logits = logits.masked_fill(masks.squeeze(-1) < 0.5, -1e4)
        weights = torch.softmax(logits, dim=1) * masks.squeeze(-1)
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        weights = weights / denom
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        return fused


class BilateralReasoningModule(nn.Module):
    """
    Fuse f_left, f_right, and optional |f_left - f_right| into f_patient [B, feat_dim].
    """

    def __init__(self, feat_dim=512, use_bilateral_asymmetry=True):
        super().__init__()
        self.use_bilateral_asymmetry = use_bilateral_asymmetry
        in_dim = feat_dim * 3 if use_bilateral_asymmetry else feat_dim * 2
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, f_left, f_right, left_mask, right_mask):
        # Side masks: [B] — if a breast has no views, zero that side vector before fusion.
        lm = left_mask.view(-1, 1)
        rm = right_mask.view(-1, 1)
        f_left = f_left * lm
        f_right = f_right * rm

        if self.use_bilateral_asymmetry:
            f_asym = torch.abs(f_left - f_right)
            patient = self.fusion(torch.cat([f_left, f_right, f_asym], dim=1))
        else:
            patient = self.fusion(torch.cat([f_left, f_right], dim=1))
        return patient


class DensityEmbedding(nn.Module):
    """Map discrete density index (A–D, NA) to [B, emb_dim]."""

    def __init__(self, num_categories=5, emb_dim=32):
        super().__init__()
        self.emb = nn.Embedding(num_categories, emb_dim)

    def forward(self, density_idx):
        return self.emb(density_idx)


class MultiViewBilateralRiskModel(nn.Module):
    """
    Full pipeline: four views -> lateral fusion -> bilateral reasoning -> risk head.

    Optional Top-K ROI branch (per view) when use_roi_branch=True.
    ROI modules are only constructed when enabled (lazy import of temporal_diff_roi).

    Forward returns dict compatible with existing risk training:
      risk_prediction: {pred_fused, pred_cur, pred_pri} each [B, 6] cumulative probs
      (6 steps = years 0..5 hazard bins; matches masked BCE targets in dataloader)
    """

    def __init__(
        self,
        registration_model,
        num_years=5,
        feat_dim=512,
        use_bilateral_asymmetry=True,
        use_density=False,
        use_roi_branch: bool = False,
        roi_topk: int = 3,
        roi_patch_size: int = 64,
        roi_from_feature: bool = False,
        diff_map_normalize: str = "zscore",
        roi_aggregation: str = "attention",
        roi_importance_mode: str = "diff_abs_mean",
        roi_pair_encoding: str = "mean",
        roi_time_conditioning: bool = False,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.use_bilateral_asymmetry = use_bilateral_asymmetry
        self.use_density = use_density
        self.use_roi_branch = bool(use_roi_branch)
        self.roi_topk = int(roi_topk)
        self.roi_patch_size = int(roi_patch_size)
        self.roi_from_feature = bool(roi_from_feature)
        self.diff_map_normalize = diff_map_normalize
        self.roi_importance_mode = roi_importance_mode

        self.shared_encoder = ResNet18Encoder()
        self.view_encoder = ViewLevelLongitudinalEncoder(
            registration_model, self.shared_encoder, feat_dim=feat_dim
        )
        self.lateral_fusion = MaskedViewFusion(feat_dim=feat_dim)
        self.bilateral_module = BilateralReasoningModule(
            feat_dim=feat_dim, use_bilateral_asymmetry=use_bilateral_asymmetry
        )

        self.roi_aggregator = None
        self.feat2rgb = None
        self.view_roi_fusion = None
        if self.use_roi_branch:
            from src.models.temporal_diff_roi import RoiAggregator

            self.roi_aggregator = RoiAggregator(
                feat_dim,
                mode=roi_aggregation,
                pair_encoding=roi_pair_encoding,
                time_conditioning=roi_time_conditioning,
            )
            if roi_from_feature:
                self.feat2rgb = nn.Conv2d(feat_dim, 3, kernel_size=1)
            self.view_roi_fusion = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
            )

        head_in = feat_dim
        if use_density:
            self.density_embed = DensityEmbedding(num_categories=5, emb_dim=32)
            head_in = feat_dim + 32
        else:
            self.density_embed = None

        self.patient_mlp = nn.Sequential(
            nn.Linear(head_in, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.cumulative_prob_layer = CumulativeProbabilityLayer(
            num_features=feat_dim, max_followup=num_years + 1
        )
        self.cumulative_prob_layer_left = CumulativeProbabilityLayer(
            num_features=feat_dim, max_followup=num_years + 1
        )
        self.cumulative_prob_layer_right = CumulativeProbabilityLayer(
            num_features=feat_dim, max_followup=num_years + 1
        )

        if registration_model is not None:
            registration_model.eval()
            for p in registration_model.parameters():
                p.requires_grad = False

    def _roi_per_view(self, img_cur_3, img_warp_3, time_gap):
        """Top-K ROI vector [B, feat_dim] for one view (imports temporal_diff_roi)."""
        from src.models.temporal_diff_roi import (
            run_roi_feature_branch,
            run_roi_image_branch,
        )

        tg = time_gap.float() if time_gap is not None else None
        if self.roi_from_feature:
            f_cur = self.shared_encoder(img_cur_3)
            f_warp = self.shared_encoder(img_warp_3)
            return run_roi_feature_branch(
                self.shared_encoder,
                self.feat2rgb,
                f_cur,
                f_warp,
                self.roi_aggregator,
                self.roi_topk,
                self.roi_patch_size,
                self.diff_map_normalize,
                self.roi_importance_mode,
                tg,
            )
        return run_roi_image_branch(
            self.shared_encoder,
            img_cur_3,
            img_warp_3,
            self.roi_aggregator,
            self.roi_topk,
            self.roi_patch_size,
            self.diff_map_normalize,
            self.roi_importance_mode,
            tg,
        )

    def _encode_views(self, batch_views, time_gap=None):
        """batch_views[vk] has current/prior/mask — returns per-view [B, feat_dim]."""
        view_vecs = {}
        for vk in VIEW_KEYS:
            cur = batch_views[vk]["current"]
            pri = batch_views[vk]["prior"]
            mask = batch_views[vk]["mask"].view(-1, 1)
            if self.use_roi_branch:
                f_view, _, img_cur_3, img_warp_3 = self.view_encoder(
                    cur, pri, return_alignment_tensors=True
                )
                f_roi = self._roi_per_view(img_cur_3, img_warp_3, time_gap)
                f_view = self.view_roi_fusion(
                    torch.cat([f_view, f_roi], dim=1)
                )
            else:
                f_view, _ = self.view_encoder(cur, pri)
            view_vecs[vk] = f_view * mask
        return view_vecs

    def forward(self, batch, time_gap):
        """
        Args:
            batch: collated multiview dict (views + masks + density_idx)
            time_gap: [B] years between current and prior exam (reserved for extensions)
        """
        view_vecs = self._encode_views(batch, time_gap=time_gap)

        f_left = self.lateral_fusion(
            [view_vecs[vk] for vk in LEFT_VIEWS],
            [batch[vk]["mask"] for vk in LEFT_VIEWS],
        )
        f_right = self.lateral_fusion(
            [view_vecs[vk] for vk in RIGHT_VIEWS],
            [batch[vk]["mask"] for vk in RIGHT_VIEWS],
        )

        left_mask = torch.clamp(
            batch["L_CC"]["mask"] + batch["L_MLO"]["mask"], max=1.0
        )
        right_mask = torch.clamp(
            batch["R_CC"]["mask"] + batch["R_MLO"]["mask"], max=1.0
        )

        f_patient = self.bilateral_module(f_left, f_right, left_mask, right_mask)

        if self.use_density and self.density_embed is not None:
            d_emb = self.density_embed(batch["density_idx"].to(f_patient.device))
            f_patient = torch.cat([f_patient, d_emb], dim=1)

        f_patient = self.patient_mlp(f_patient)

        pred_fused = torch.sigmoid(self.cumulative_prob_layer(f_patient.float()))
        pred_cur = torch.sigmoid(self.cumulative_prob_layer_left(f_left.float()))
        pred_pri = torch.sigmoid(self.cumulative_prob_layer_right(f_right.float()))

        return {
            "risk_prediction": {
                "pred_fused": pred_fused,
                "pred_cur": pred_cur,
                "pred_pri": pred_pri,
            },
            "f_left": f_left,
            "f_right": f_right,
            "f_patient": f_patient,
            "view_features": view_vecs,
        }
