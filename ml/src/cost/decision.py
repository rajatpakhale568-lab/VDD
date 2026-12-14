"""Repair vs. Replace decision logic driven by `ml/configs/pricing.yaml`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from ml.src.dataset.constants import ML_ROOT

DEFAULT_PRICING_CONFIG: Path = ML_ROOT / "configs" / "pricing.yaml"


@lru_cache(maxsize=4)
def load_pricing_config(config_path: Path = DEFAULT_PRICING_CONFIG) -> dict[str, Any]:
    """Load and cache the pricing YAML configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Pricing config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return cfg


def normalize_token(value: str) -> str:
    """Normalize make/model/part/damage tokens for dictionary lookup."""
    return "_".join(value.strip().lower().replace("-", "_").split())


def decide_repair_or_replace(
    part: str,
    damage_type: str,
    severity: str,
    area_ratio: float,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> tuple[str, str]:
    """Decide whether a damaged part should be `'repair'` or `'replace'` with a reason."""
    cfg = config if config is not None else load_pricing_config(config_path)
    rvr = cfg["repair_vs_replace"]

    norm_part = normalize_token(part)
    norm_dmg = normalize_token(damage_type)
    norm_sev = normalize_token(severity)
    clamped_area = max(0.0, min(1.0, float(area_ratio)))

    pair_key = f"{norm_part}:{norm_dmg}"
    always_replace = {normalize_token(p).replace(":", ":") for p in rvr["always_replace_pairs"]}
    # Preserve colon separator when checking normalized part:damage pair
    always_pairs_norm = {
        ":".join(normalize_token(seg) for seg in item.split(":", 1))
        for item in rvr["always_replace_pairs"]
    }

    if pair_key in always_pairs_norm:
        return "replace", f"Safety/non-repairable component damage ({pair_key})"

    replace_area_thresh = float(rvr["replace_area_threshold"])
    if clamped_area >= replace_area_thresh:
        return "replace", f"Damage area_ratio ({clamped_area:.2f}) >= {replace_area_thresh:.2f}"

    severe_replace_thresh = float(rvr["severe_replace_area_threshold"])
    if norm_sev == "severe" and clamped_area >= severe_replace_thresh:
        return (
            "replace",
            f"Severe damage with area_ratio ({clamped_area:.2f}) >= {severe_replace_thresh:.2f}",
        )

    return "repair", "Repairable within panel area and severity thresholds"
