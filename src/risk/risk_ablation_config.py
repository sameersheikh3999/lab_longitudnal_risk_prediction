"""
Unified CLI ablation config for ImgAlign risk prediction.

Three toggles (all require --use_img_alignment True):
  - use_roi_branch: Top-K temporal-difference ROI (global–local)
  - use_multiview: exam-level L_CC / L_MLO / R_CC / R_MLO
  - use_bilateral_asymmetry: |f_left - f_right| after lateral fusion (requires multiview)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any


def parse_bool_flag(value: Any, default: bool = False) -> bool:
    """Parse True/False strings, bools, or None."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off", ""):
        return False
    raise ValueError(f"Cannot parse boolean flag from: {value!r}")


@dataclass
class RiskAblationConfig:
    use_roi_branch: bool = False
    use_multiview: bool = False
    use_bilateral_asymmetry: bool = False
    use_density: bool = False
    use_img_alignment: bool = True
    risk_model_type: str = "classic"
    dataset: str = "EMBED"

    def validate(self) -> None:
        if not self.use_img_alignment:
            raise ValueError("Ablation ImgAlign experiments require use_img_alignment=True.")
        if self.use_bilateral_asymmetry and not self.use_multiview:
            raise ValueError(
                "use_bilateral_asymmetry=True requires use_multiview=True "
                "(bilateral asymmetry is defined on f_left vs f_right after multi-view fusion)."
            )
        if self.use_density and not self.use_multiview:
            raise ValueError("use_density=True requires use_multiview=True.")

    @property
    def experiment_slug(self) -> str:
        """Checkpoint / log slug for this ablation combination."""
        parts = ["imgalign"]
        if self.use_roi_branch:
            parts.append("roi")
        if self.use_multiview:
            parts.append("multiview")
        if self.use_bilateral_asymmetry:
            parts.append("bilateral")
        if self.use_density:
            parts.append("density")
        if len(parts) == 1:
            parts.append("baseline")
        return "_".join(parts)

    @property
    def experiment_label(self) -> str:
        mapping = {
            (False, False, False): "1. Baseline ImgAlign",
            (True, False, False): "2. ImgAlign + ROI",
            (False, True, False): "3. ImgAlign + Multi-view",
            (False, True, True): "4. ImgAlign + Multi-view + Bilateral",
            (True, True, False): "5. ImgAlign + ROI + Multi-view",
            (True, True, True): "6. Full proposed model (ROI + Multi-view + Bilateral)",
        }
        key = (self.use_roi_branch, self.use_multiview, self.use_bilateral_asymmetry)
        return mapping.get(key, f"Custom ablation {key}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RiskAblationConfig":
        keys = {
            "use_roi_branch",
            "use_multiview",
            "use_bilateral_asymmetry",
            "use_density",
            "use_img_alignment",
            "risk_model_type",
            "dataset",
        }
        kwargs = {k: data[k] for k in keys if k in data}
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    @classmethod
    def load_json_if_present(cls, out_dir: str, args) -> "RiskAblationConfig":
        """Prefer saved config.json from training; fall back to CLI args."""
        path = os.path.join(out_dir, "config.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            return cls.from_dict(payload)
        return cls.from_training_args(args)

    def save_json(self, out_dir: str, extra: dict | None = None) -> str:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "config.json")
        payload = {
            "experiment_label": self.experiment_label,
            "experiment_slug": self.experiment_slug,
            **self.to_dict(),
        }
        if extra:
            payload["extra"] = extra
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    def log_lines(self) -> list[str]:
        return [
            "=" * 72,
            f"Risk ablation: {self.experiment_label}",
            f"  slug: {self.experiment_slug}",
            f"  use_roi_branch (Top-K global–local ROI): {self.use_roi_branch}",
            f"  use_multiview (exam-level 4-view):       {self.use_multiview}",
            f"  use_bilateral_asymmetry (|L-R| fusion):  {self.use_bilateral_asymmetry}",
            f"  use_density:                             {self.use_density}",
            f"  risk_model_type (AGGL legacy):           {self.risk_model_type}",
            "=" * 72,
        ]

    @classmethod
    def from_training_args(cls, args) -> "RiskAblationConfig":
        """Build config from argparse Namespace (train or test)."""
        legacy_multiview = parse_bool_flag(
            getattr(args, "use_multiview_bilateral", False), default=False
        )
        use_multiview = (
            parse_bool_flag(getattr(args, "use_multiview", False), default=False)
            or legacy_multiview
        )

        if parse_bool_flag(getattr(args, "use_bilateral_asymmetry", False), default=False):
            use_bilateral = True
        elif parse_bool_flag(getattr(args, "no_bilateral_asymmetry", False), default=False):
            use_bilateral = False
        elif legacy_multiview:
            # Backward compatible default for --use_multiview_bilateral-only runs
            use_bilateral = True
        else:
            use_bilateral = False

        preset = (getattr(args, "multiview_ablation", "") or "").strip().lower()
        if preset == "fusion":
            use_bilateral = False
        elif preset in ("bilateral", "density"):
            use_bilateral = True

        use_roi = parse_bool_flag(getattr(args, "use_roi_branch", "False"), default=False)
        if getattr(args, "risk_model_type", "classic") == "baseline_alignment":
            use_roi = False

        use_density = parse_bool_flag(getattr(args, "use_density", False), default=False)
        if preset == "density":
            use_density = True

        cfg = cls(
            use_roi_branch=use_roi,
            use_multiview=use_multiview,
            use_bilateral_asymmetry=use_bilateral,
            use_density=use_density,
            use_img_alignment=parse_bool_flag(
                getattr(args, "use_img_alignment", "True"), default=True
            ),
            risk_model_type=getattr(args, "risk_model_type", "classic"),
            dataset=getattr(args, "dataset", "EMBED"),
        )
        cfg.validate()
        return cfg
