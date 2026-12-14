"""Rule-based repair cost engine returning INR parts, labour, paint, GST, and total."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ml.src.cost.decision import (
    DEFAULT_PRICING_CONFIG,
    decide_repair_or_replace,
    load_pricing_config,
    normalize_token,
)


def resolve_vehicle_segment(
    make: str,
    model: str,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> str:
    """Resolve `(make, model)` into a vehicle segment (`hatchback`, `sedan`, `suv`, `luxury`)."""
    cfg = config if config is not None else load_pricing_config(config_path)
    make_map: dict[str, dict[str, str]] = cfg["make_model_segments"]
    norm_make = normalize_token(make)
    norm_model = normalize_token(model)

    if norm_make in make_map:
        models_for_make = make_map[norm_make]
        if norm_model in models_for_make:
            return str(models_for_make[norm_model])
        if "default" in models_for_make:
            return str(models_for_make["default"])
    return str(cfg["default_segment"])


def compute_age_multiplier(
    year: int,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> float:
    """Compute age depreciation / aftermarket availability multiplier on parts price."""
    cfg = config if config is not None else load_pricing_config(config_path)
    ref_year = int(cfg["reference_year"])
    dep = cfg["depreciation"]
    annual_rate = float(dep["annual_rate"])
    max_discount = float(dep["max_discount"])
    min_mult = float(dep["min_multiplier"])

    age = max(0, ref_year - int(year))
    discount = min(max_discount, age * annual_rate)
    return max(min_mult, 1.0 - discount)


def calculate_single_damage_cost(
    make: str,
    model: str,
    year: int,
    part: str,
    damage_type: str,
    severity: str,
    area_ratio: float,
    city_tier: str = "tier_1",
    segment: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> dict[str, Any]:
    """Compute itemized INR repair/replace cost breakdown for a single damage instance."""
    cfg = config if config is not None else load_pricing_config(config_path)

    resolved_segment = (
        normalize_token(segment)
        if segment
        else resolve_vehicle_segment(make, model, config=cfg)
    )
    seg_multipliers: dict[str, float] = cfg["vehicle_segments"]
    seg_mult = float(seg_multipliers.get(resolved_segment, seg_multipliers[cfg["default_segment"]]))

    parts_catalog: dict[str, dict[str, Any]] = cfg["parts"]
    norm_part = normalize_token(part)
    part_info = parts_catalog.get(norm_part, parts_catalog["default_part"])
    part_category = str(part_info["category"])
    base_replace_price = float(part_info["base_replace_price"])
    is_paintable = bool(part_info["paintable"])

    norm_dmg = normalize_token(damage_type)
    norm_sev = normalize_token(severity)
    if norm_sev not in cfg["severity_factors"]:
        norm_sev = "moderate"

    norm_tier = normalize_token(city_tier)
    if norm_tier not in cfg["labour_rates_inr"]:
        norm_tier = str(cfg["default_city_tier"])

    clamped_area = max(0.0, min(1.0, float(area_ratio)))
    decision, decision_reason = decide_repair_or_replace(
        part=norm_part,
        damage_type=norm_dmg,
        severity=norm_sev,
        area_ratio=clamped_area,
        config=cfg,
    )

    age_mult = compute_age_multiplier(year=year, config=cfg)
    rvr = cfg["repair_vs_replace"]
    dmg_factor = float(cfg["damage_type_factors"].get(norm_dmg, cfg["default_damage_factor"]))
    sev_factor = float(cfg["severity_factors"][norm_sev])

    # 1. Parts cost (INR)
    effective_part_value = base_replace_price * seg_mult * age_mult
    if decision == "replace":
        parts_cost = effective_part_value * float(rvr["replace_parts_fraction"])
    else:
        repair_frac = float(rvr["repair_parts_fraction"][norm_sev])
        area_scale = 0.65 + 0.35 * min(1.0, clamped_area / max(float(rvr["replace_area_threshold"]), 1e-6))
        parts_cost = effective_part_value * repair_frac * area_scale

    # 2. Labour cost (INR)
    base_labour = float(cfg["labour_rates_inr"][norm_tier][part_category])
    seg_labour_scale = 0.75 + 0.25 * seg_mult
    if decision == "replace":
        action_labour_mult = float(rvr["replace_labour_multiplier"])
    else:
        action_labour_mult = float(rvr["repair_labour_multiplier"][norm_sev])
    labour_cost = base_labour * seg_labour_scale * action_labour_mult * dmg_factor

    # 3. Paint cost (INR)
    if not is_paintable:
        paint_cost = 0.0
    else:
        base_paint = float(cfg["paint_cost_per_panel_inr"][norm_tier])
        paint_seg_scale = 0.85 + 0.15 * seg_mult
        paint_frac_key = "replace" if decision == "replace" else norm_sev
        paint_frac = float(cfg["paint_severity_fractions"][paint_frac_key])
        # Slight upward modulation by area_ratio for partial vs full panel blending
        paint_area_scale = 0.85 + 0.15 * (clamped_area if decision == "repair" else 1.0)
        paint_cost = base_paint * paint_seg_scale * paint_frac * paint_area_scale

    # Apply mild severity modulation on consumables/total realism without distorting replace price
    if decision == "repair":
        labour_cost *= 0.85 + 0.25 * sev_factor

    parts_cost = round(parts_cost, 2)
    labour_cost = round(labour_cost, 2)
    paint_cost = round(paint_cost, 2)
    subtotal = round(parts_cost + labour_cost + paint_cost, 2)
    gst_rate = float(cfg["gst_rate"])
    gst = round(subtotal * gst_rate, 2)
    total_cost = round(subtotal + gst, 2)

    return {
        "part": norm_part,
        "part_category": part_category,
        "segment": resolved_segment,
        "city_tier": norm_tier,
        "decision": decision,
        "decision_reason": decision_reason,
        "parts_cost": parts_cost,
        "labour_cost": labour_cost,
        "paint_cost": paint_cost,
        "subtotal": subtotal,
        "gst": gst,
        "total_cost": total_cost,
    }
