"""
Alignment-Guided Global–Local (AGGL) risk network.

Builds on frozen MammoRegNet image alignment + ResNet-18 global encoder,
optional hybrid pixel/feature difference map, top-K ROI local encoder,
optional bilateral asymmetry, optional time-decayed multi-prior fusion.

Ablation toggles: use_roi, use_asymmetry, use_timedecay (plus lambda_pixel / lambda_feature).

Forward signature matches classic ImgAlign for core args; optional kwargs for asymmetry / multi-prior.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.asymmetry_module import bilateral_asymmetry_features
from src.models.model_feat_alignment import ResNet18Encoder
from src.models.model_risk_prediction import (
    ContinuousPosEncoding,
    CumulativeProbabilityLayer,
)
from src.models.roi_extractor_aggl import extract_topk_rois
from src.models.time_decay_fusion import fuse_prior_features_time_decay


class LocalROIEncoder(nn.Module):
    """Separate ResNet-18 trunk over ROI crops; attention or mean pool over K."""

    def __init__(self, roi_pooling: str = "attention"):
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.roi_pooling = roi_pooling
        if roi_pooling == "attention":
            self.attn = nn.Sequential(
                nn.Linear(512, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )
        elif roi_pooling != "mean":
            raise ValueError(f"roi_pooling must be mean|attention, got {roi_pooling}")

    def forward(self, rois: torch.Tensor) -> torch.Tensor:
        """rois: (B, K, C, H, W) -> (B, 512)"""
        B, K, c, h, w = rois.shape
        z = self.encoder(rois.reshape(B * K, c, h, w))
        z = F.adaptive_avg_pool2d(z, 1).flatten(1).reshape(B, K, -1)
        if self.roi_pooling == "mean":
            return z.mean(dim=1)
        scores = self.attn(z).squeeze(-1)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (z * w).sum(dim=1)


class AGGLFusedRiskHead(nn.Module):
    """MLP on concatenated global-local-asymmetry vector + cumulative hazard heads."""

    def __init__(self, num_years: int = 5, in_dim: int = 512 * 5):
        super().__init__()
        hid = 1024
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hid, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.cumulative_prob_layer_fused = CumulativeProbabilityLayer(
            num_features=512, max_followup=num_years + 1
        )
        self.cumulative_prob_layer_cur = CumulativeProbabilityLayer(
            num_features=512, max_followup=num_years + 1
        )
        self.cumulative_prob_layer_pri = CumulativeProbabilityLayer(
            num_features=512, max_followup=num_years + 1
        )

    def forward(
        self,
        parts512: list[torch.Tensor],
        f_cur_p: torch.Tensor,
        f_pri_raw_p: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """parts512: five (B,512) tensors — cur, fused prior, delta(time), local, asym."""
        x = torch.cat(parts512, dim=1)
        fused = self.mlp(x)
        return {
            "pred_fused": torch.sigmoid(self.cumulative_prob_layer_fused(fused)),
            "pred_cur": torch.sigmoid(self.cumulative_prob_layer_cur(f_cur_p)),
            "pred_pri": torch.sigmoid(self.cumulative_prob_layer_pri(f_pri_raw_p)),
        }


class AlignmentGuidedGlobalLocalRiskNet(nn.Module):
    def __init__(
        self,
        registration_model: nn.Module | None,
        num_years: int = 5,
        use_roi: bool = True,
        use_asymmetry: bool = True,
        use_timedecay: bool = False,
        roi_top_k: int = 4,
        roi_size: int = 224,
        lambda_pixel: float = 1.0,
        lambda_feature: float = 0.0,
        time_decay_gamma: float = 0.5,
        local_encoder_type: str = "resnet18",
        roi_pooling: str = "attention",
    ):
        super().__init__()
        self.num_years = num_years
        self.use_roi = use_roi
        self.use_asymmetry = use_asymmetry
        self.use_timedecay = use_timedecay
        self.roi_top_k = roi_top_k
        self.roi_size = roi_size
        self.lambda_pixel = lambda_pixel
        self.lambda_feature = lambda_feature
        self.time_decay_gamma = time_decay_gamma
        self.local_encoder_type = local_encoder_type

        self.registration_model = registration_model
        if self.registration_model is not None:
            self.registration_model.eval()
            for p in self.registration_model.parameters():
                p.requires_grad = False

        self.global_encoder = ResNet18Encoder()
        if local_encoder_type != "resnet18":
            raise ValueError("Only local_encoder_type='resnet18' is supported.")
        self.local_encoder = LocalROIEncoder(roi_pooling=roi_pooling) if use_roi else None

        self.pos_enc_delta = ContinuousPosEncoding(dim=512)
        self.risk_head = AGGLFusedRiskHead(num_years=num_years, in_dim=512 * 5)

    @staticmethod
    def _expand_channels(img: torch.Tensor) -> torch.Tensor:
        return img if img.shape[1] == 3 else img.repeat(1, 3, 1, 1)

    def forward(
        self,
        img_cur: torch.Tensor,
        img_pri: torch.Tensor,
        time_gap: torch.Tensor,
        contralateral_current: torch.Tensor | None = None,
        asymmetry_valid: torch.Tensor | None = None,
        multi_prior_images: torch.Tensor | None = None,
        multi_prior_delta_years: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        cur = self._expand_channels(img_cur)
        pri = self._expand_channels(img_pri)

        # MammoRegNet is 1-channel; mirror CombinedImgAlignmentRiskModel (register before RGB repeat).
        priors_for_reg: list[torch.Tensor] = [img_pri]
        if multi_prior_images is not None and multi_prior_images.numel() > 0 and multi_prior_images.shape[1] > 0:
            for j in range(multi_prior_images.shape[1]):
                priors_for_reg.append(multi_prior_images[:, j])

        warped_all: list[torch.Tensor] = []
        deformation_field = None
        with torch.no_grad():
            for p_mov in priors_for_reg:
                reg_outputs = self.registration_model(img_cur, p_mov)
                warped_all.append(self._expand_channels(reg_outputs[0]))
                deformation_field = reg_outputs[1]

        warped_pri = warped_all[-1]

        f_cur = self.global_encoder(cur)
        f_pri_raw = self.global_encoder(pri)
        f_al = self.global_encoder(warped_pri)

        # --- Hybrid difference map ---
        pixel_diff = (cur - warped_pri).abs().mean(dim=1, keepdim=True)
        feat_diff_hw = (f_cur - f_al).abs().mean(dim=1, keepdim=True)
        feat_diff_up = F.interpolate(
            feat_diff_hw, size=cur.shape[2:], mode="bilinear", align_corners=False
        )

        def _norm01(t: torch.Tensor) -> torch.Tensor:
            flat = t.view(t.size(0), -1)
            lo = flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
            hi = flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
            return (t - lo) / (hi - lo + 1e-6)

        hybrid = self.lambda_pixel * _norm01(pixel_diff) + self.lambda_feature * _norm01(feat_diff_up)

        # --- Optional time-decayed fusion over multiple aligned priors ---
        B = cur.size(0)
        T = len(warped_all)
        feats_stack = None
        if T > 1:
            feats_stack = torch.stack(
                [
                    F.adaptive_avg_pool2d(self.global_encoder(w), 1).flatten(1)
                    for w in warped_all
                ],
                dim=1,
            )
        if (
            feats_stack is not None
            and self.use_timedecay
            and multi_prior_delta_years is not None
            and multi_prior_delta_years.shape == (B, T)
        ):
            f_pri_fused = fuse_prior_features_time_decay(
                feats_stack, multi_prior_delta_years, self.time_decay_gamma
            )
        elif feats_stack is not None:
            f_pri_fused = feats_stack.mean(dim=1)
        else:
            f_pri_fused = F.adaptive_avg_pool2d(f_al, 1).flatten(1)

        # --- Local ROI branch ---
        if self.use_roi and self.local_encoder is not None:
            rois = extract_topk_rois(cur, hybrid, self.roi_top_k, self.roi_size)
            f_local = self.local_encoder(rois.float())
        else:
            f_local = torch.zeros_like(f_pri_fused)

        # --- Asymmetry ---
        if self.use_asymmetry:
            f_asym, _mask = bilateral_asymmetry_features(
                self.global_encoder, img_cur, contralateral_current, asymmetry_valid
            )
        else:
            f_asym = torch.zeros_like(f_pri_fused)

        # Time-encoded delta vector (match ROI-branch style: pool signed map then PE)
        f_diff_map = f_cur - f_al
        tg = time_gap.float() if time_gap.dtype not in (torch.float32, torch.float64) else time_gap
        fdg = F.adaptive_avg_pool2d(f_diff_map, 1).flatten(1)
        fdg_t = self.pos_enc_delta(fdg.unsqueeze(0), tg).squeeze(0)

        f_cur_p = F.adaptive_avg_pool2d(f_cur, 1).flatten(1)
        f_pri_raw_p = F.adaptive_avg_pool2d(f_pri_raw, 1).flatten(1)

        parts = [
            f_cur_p,
            f_pri_fused,
            fdg_t,
            f_local,
            f_asym,
        ]

        if f_cur.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                risk_pred = self.risk_head(
                    [p.float() for p in parts],
                    f_cur_p.float(),
                    f_pri_raw_p.float(),
                )
        else:
            risk_pred = self.risk_head(
                [p.float() for p in parts],
                f_cur_p.float(),
                f_pri_raw_p.float(),
            )

        f_diff_norm = (f_cur - f_al).abs()
        mean = f_diff_norm.mean(dim=(2, 3), keepdim=True)
        std = f_diff_norm.std(dim=(2, 3), keepdim=True) + 1e-6
        f_diff = (f_diff_norm - mean) / std

        return {
            "risk_prediction": risk_pred,
            "deformation_field": deformation_field,
            "aligned_prior_feature": f_al,
            "prior_feature_before_alignment": f_pri_raw,
            "current_feature": f_cur,
            "diff_feature": f_diff,
            "temporal_diff_global_map": f_diff_map,
            "f_roi_aggregated": f_local if self.use_roi else None,
            "hybrid_diff_map": hybrid,
            # Spatial aligned prior (same grid as current) for ROI visualization / debugging
            "aligned_prior_image": warped_pri,
        }
