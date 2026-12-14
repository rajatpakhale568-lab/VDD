"""Rule-based vehicle damage severity scoring driven by `ml/configs/severity.yaml`."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from ml.src.dataset.constants import ML_ROOT

DEFAULT_SEVERITY_CONFIG: Path = ML_ROOT / "configs" / "severity.yaml"


@lru_cache(maxsize=4)
def load_severity_config(config_path: Path = DEFAULT_SEVERITY_CONFIG) -> dict[str, Any]:
    """Load severity YAML configuration and cache it by path."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Severity config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML structure in {config_path}")
    return cfg


def compute_rule_score(
    damage_type: str,
    area_ratio: float,
    confidence: float = 1.0,
    count: int = 1,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_SEVERITY_CONFIG,
) -> float:
    """Compute a normalized continuous severity score in `[0.0, 1.0]` from YAML rules."""
    cfg = config if config is not None else load_severity_config(config_path)
    type_weights: dict[str, float] = cfg["damage_type_weights"]
    default_type_weight = float(cfg["default_damage_weight"])

    scoring = cfg["rule_scoring"]
    feat_weights = scoring["feature_weights"]
    area_sat = float(scoring["area_saturation_ratio"])
    count_sat = int(scoring["count_saturation"])

    norm_type = damage_type.strip().lower().replace("-", "_").replace(" ", "_")
    type_score = float(type_weights.get(norm_type, default_type_weight))

    clamped_area = max(0.0, min(1.0, float(area_ratio)))
    area_score = min(1.0, clamped_area / max(area_sat, 1e-6))

    safe_count = max(1, int(count))
    if count_sat <= 1:
        count_score = 1.0
    else:
        count_score = min(1.0, float(safe_count - 1) / float(count_sat - 1))

    conf_score = max(0.0, min(1.0, float(confidence)))

    raw_score = (
        float(feat_weights["damage_type"]) * type_score
        + float(feat_weights["area_ratio"]) * area_score
        + float(feat_weights["damage_count"]) * count_score
        + float(feat_weights["confidence"]) * conf_score
    )
    weight_sum = (
        float(feat_weights["damage_type"])
        + float(feat_weights["area_ratio"])
        + float(feat_weights["damage_count"])
        + float(feat_weights["confidence"])
    )
    normalized = raw_score / weight_sum if weight_sum > 0.0 else raw_score
    return round(max(0.0, min(1.0, normalized)), 4)


def rule_severity(
    damage_type: str,
    area_ratio: float,
    confidence: float = 1.0,
    count: int = 1,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_SEVERITY_CONFIG,
) -> tuple[str, float]:
    """Return `(severity_label, score)` using thresholds and weights from `severity.yaml`."""
    cfg = config if config is not None else load_severity_config(config_path)
    classes: list[str] = list(cfg["severity_classes"])
    thresholds = cfg["rule_scoring"]["thresholds"]
    moderate_min = float(thresholds["moderate_min"])
    severe_min = float(thresholds["severe_min"])

    score = compute_rule_score(
        damage_type=damage_type,
        area_ratio=area_ratio,
        confidence=confidence,
        count=count,
        config=cfg,
        config_path=config_path,
    )

    if score >= severe_min:
        label = classes[2]
    elif score >= moderate_min:
        label = classes[1]
    else:
        label = classes[0]
    return label, score


def rule_severity_distribution(
    damage_type: str,
    area_ratio: float,
    confidence: float = 1.0,
    count: int = 1,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_SEVERITY_CONFIG,
) -> tuple[dict[str, float], float]:
    """Convert rule score into a normalized probability distribution over severity classes."""
    cfg = config if config is not None else load_severity_config(config_path)
    classes: list[str] = list(cfg["severity_classes"])
    thresholds = cfg["rule_scoring"]["thresholds"]
    moderate_min = float(thresholds["moderate_min"])
    severe_min = float(thresholds["severe_min"])
    sigma = max(1e-4, float(cfg["rule_scoring"]["distribution_sigma"]))

    score = compute_rule_score(
        damage_type=damage_type,
        area_ratio=area_ratio,
        confidence=confidence,
        count=count,
        config=cfg,
        config_path=config_path,
    )

    centers = {
        classes[0]: moderate_min * 0.5,
        classes[1]: (moderate_min + severe_min) * 0.5,
        classes[2]: (severe_min + 1.0) * 0.5,
    }
    raw_probs = {
        cls_name: math.exp(-0.5 * ((score - center) / sigma) ** 2)
        for cls_name, center in centers.items()
    }
    total = sum(raw_probs.values())
    probs = {k: v / total for k, v in raw_probs.items()}
    return probs, score
