"""AGGL thesis model presets (legacy path when multiview is off)."""

AGGL_FORWARD_TYPES = frozenset(
    {
        "alignment_roi",
        "alignment_roi_asymmetry",
        "alignment_roi_asymmetry_timedecay",
    }
)

AGGL_PRESETS = {
    "alignment_roi": {"use_roi": True, "use_asymmetry": False, "use_timedecay": False},
    "alignment_roi_asymmetry": {"use_roi": True, "use_asymmetry": True, "use_timedecay": False},
    "alignment_roi_asymmetry_timedecay": {
        "use_roi": True,
        "use_asymmetry": True,
        "use_timedecay": True,
    },
}


def parse_aggl_tri_state(flag: str | None, default: bool) -> bool:
    if flag is None or str(flag).strip().lower() in ("auto", ""):
        return default
    return str(flag).strip().lower() == "true"
