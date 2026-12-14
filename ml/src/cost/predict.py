"""Final repair cost prediction API with LightGBM + quantile range and part deduplication."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd

from ml.src.cost.decision import DEFAULT_PRICING_CONFIG, load_pricing_config, normalize_token
from ml.src.cost.features import engineer_cost_features
from ml.src.cost.rules_engine import calculate_single_damage_cost, resolve_vehicle_segment
from ml.src.dataset.constants import PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_cost_model_bundle(
    model_path: Optional[Path] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> Optional[dict[str, Any]]:
    """Load the saved joblib cost model bundle if present on disk."""
    cfg = load_pricing_config(config_path)
    resolved = model_path or (PROJECT_ROOT / cfg["training"]["model_path"])
    if not resolved.is_file():
        return None
    return joblib.load(resolved)


def _predict_single_with_bundle(
    row_dict: dict[str, Any],
    rule_res: dict[str, Any],
    bundle: Optional[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[float, float, float, float, float, float]:
    """Return `(parts, labour, paint, total, total_min, total_max)` for one damage item."""
    gst_rate = float(cfg["gst_rate"])
    if bundle is None:
        total = float(rule_res["total_cost"])
        return (
            float(rule_res["parts_cost"]),
            float(rule_res["labour_cost"]),
            float(rule_res["paint_cost"]),
            total,
            round(total * 0.88, 2),
            round(total * 1.12, 2),
        )

    feat_df = engineer_cost_features(pd.DataFrame([row_dict]), config=cfg)
    X_enc = bundle["preprocessor"].transform(feat_df)

    pred_total = max(0.0, float(bundle["point_model"].predict(X_enc)[0]))
    pred_low = max(0.0, float(bundle["low_model"].predict(X_enc)[0]))
    pred_high = max(0.0, float(bundle["high_model"].predict(X_enc)[0]))

    pred_low = min(pred_low, pred_total)
    pred_high = max(pred_high, pred_total)

    rule_subtotal = max(1e-6, float(rule_res["subtotal"]))
    target_subtotal = pred_total / (1.0 + gst_rate)
    scale = target_subtotal / rule_subtotal

    parts = round(float(rule_res["parts_cost"]) * scale, 2)
    labour = round(float(rule_res["labour_cost"]) * scale, 2)
    paint = round(float(rule_res["paint_cost"]) * scale, 2)
    return parts, labour, paint, round(pred_total, 2), round(pred_low, 2), round(pred_high, 2)


def _deduplicate_same_part_items(
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Avoid double-charging parts replacement, panel paint, and full labour on the same part."""
    md_cfg = cfg["multi_damage"]
    labour_discount = float(md_cfg["same_part_labour_discount"])
    paint_once = bool(md_cfg["same_part_paint_once"])
    replace_supersedes = bool(md_cfg["replace_supersedes_part"])
    gst_rate = float(cfg["gst_rate"])

    by_part: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(items):
        by_part[item["part"]].append(idx)

    adjusted = [dict(item) for item in items]

    for part_name, indices in by_part.items():
        if len(indices) <= 1:
            continue

        # Choose primary damage on this part (replace > highest raw total)
        primary_idx = max(
            indices,
            key=lambda i: (1 if adjusted[i]["decision"] == "replace" else 0, adjusted[i]["total"]),
        )
        has_replace = any(adjusted[i]["decision"] == "replace" for i in indices)
        max_paint = max(adjusted[i]["paint"] for i in indices) if paint_once else 0.0
        paint_assigned = False

        for idx in indices:
            item = adjusted[idx]
            raw_total = max(1e-6, item["total"])

            if idx != primary_idx:
                if replace_supersedes and has_replace:
                    item["parts"] = 0.0
                item["labour"] = round(item["labour"] * labour_discount, 2)
                item["deduplicated"] = True
            else:
                item["deduplicated"] = False

            if paint_once:
                if not paint_assigned and item["paint"] == max_paint:
                    paint_assigned = True
                else:
                    item["paint"] = 0.0

            subtotal = round(item["parts"] + item["labour"] + item["paint"], 2)
            gst = round(subtotal * gst_rate, 2)
            new_total = round(subtotal + gst, 2)
            ratio = new_total / raw_total

            item["gst"] = gst
            item["total"] = new_total
            item["total_min"] = round(min(new_total, item["total_min"] * ratio), 2)
            item["total_max"] = round(max(new_total, item["total_max"] * ratio), 2)

    return adjusted


def predict_cost(
    vehicle_info: dict[str, Any],
    detections: list[dict[str, Any]],
    city_tier: str = "tier_1",
    model_bundle: Optional[dict[str, Any]] = None,
    model_path: Optional[Path] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> dict[str, Any]:
    """Estimate repair cost in INR with per-damage breakdown, min-max range, and decision."""
    cfg = load_pricing_config(config_path)
    make = str(vehicle_info.get("make", "maruti"))
    model = str(vehicle_info.get("model", "swift"))
    year = int(vehicle_info.get("year", cfg["reference_year"]))
    segment = vehicle_info.get("segment") or resolve_vehicle_segment(make, model, config=cfg)

    if not detections:
        return {
            "currency": cfg["currency"],
            "vehicle": {"make": make, "model": model, "year": year, "segment": segment},
            "city_tier": normalize_token(city_tier),
            "decision": "none",
            "parts_cost": 0.0,
            "labour_cost": 0.0,
            "paint_cost": 0.0,
            "gst": 0.0,
            "total": 0.0,
            "total_min": 0.0,
            "total_max": 0.0,
            "breakdown": [],
            "model_used": "none",
            "disclaimer": "Estimated cost in INR (18% GST included). Not an official insurance quote.",
        }

    bundle = model_bundle if model_bundle is not None else load_cost_model_bundle(model_path, config_path)
    raw_items: list[dict[str, Any]] = []

    for det in detections:
        part = str(det.get("part") or "bumper")
        damage_type = str(det.get("damage_type") or "dent")
        severity = str(det.get("severity") or "moderate")
        area_ratio = float(det.get("area_ratio", 0.10))

        rule_res = calculate_single_damage_cost(
            make=make,
            model=model,
            year=year,
            part=part,
            damage_type=damage_type,
            severity=severity,
            area_ratio=area_ratio,
            city_tier=city_tier,
            segment=segment,
            config=cfg,
        )

        row_dict = {
            "make": make,
            "model": model,
            "segment": rule_res["segment"],
            "year": year,
            "part": rule_res["part"],
            "damage_type": damage_type,
            "severity": severity,
            "area_ratio": area_ratio,
            "city_tier": rule_res["city_tier"],
            "decision": rule_res["decision"],
        }

        parts, labour, paint, total, total_min, total_max = _predict_single_with_bundle(
            row_dict=row_dict,
            rule_res=rule_res,
            bundle=bundle,
            cfg=cfg,
        )
        subtotal = round(parts + labour + paint, 2)
        gst = round(total - subtotal, 2)

        raw_items.append(
            {
                "part": rule_res["part"],
                "damage_type": normalize_token(damage_type),
                "severity": normalize_token(severity),
                "area_ratio": round(area_ratio, 4),
                "decision": rule_res["decision"],
                "decision_reason": rule_res["decision_reason"],
                "parts": parts,
                "labour": labour,
                "paint": paint,
                "gst": max(0.0, gst),
                "total": total,
                "total_min": total_min,
                "total_max": total_max,
                "deduplicated": False,
            }
        )

    final_items = _deduplicate_same_part_items(raw_items, cfg=cfg)

    parts_sum = round(sum(it["parts"] for it in final_items), 2)
    labour_sum = round(sum(it["labour"] for it in final_items), 2)
    paint_sum = round(sum(it["paint"] for it in final_items), 2)
    gst_sum = round(sum(it["gst"] for it in final_items), 2)
    total_sum = round(sum(it["total"] for it in final_items), 2)
    min_sum = round(min(total_sum, sum(it["total_min"] for it in final_items)), 2)
    max_sum = round(max(total_sum, sum(it["total_max"] for it in final_items)), 2)

    decisions_set = {it["decision"] for it in final_items}
    if decisions_set == {"replace"}:
        overall_decision = "replace"
    elif decisions_set == {"repair"}:
        overall_decision = "repair"
    else:
        overall_decision = "mixed"

    return {
        "currency": cfg["currency"],
        "vehicle": {"make": make, "model": model, "year": year, "segment": segment},
        "city_tier": normalize_token(city_tier),
        "decision": overall_decision,
        "parts_cost": parts_sum,
        "labour_cost": labour_sum,
        "paint_cost": paint_sum,
        "gst": gst_sum,
        "total": total_sum,
        "total_min": min_sum,
        "total_max": max_sum,
        "breakdown": final_items,
        "model_used": "lightgbm_quantile" if bundle is not None else "rules_fallback",
        "disclaimer": "Estimated cost in INR (18% GST included). Not an official insurance quote.",
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for cost prediction."""
    parser = argparse.ArgumentParser(description="Predict INR repair cost from vehicle & detections.")
    parser.add_argument("--make", default="maruti", help="Vehicle make (e.g. maruti, hyundai, bmw).")
    parser.add_argument("--model", default="swift", help="Vehicle model (e.g. swift, creta, 3_series).")
    parser.add_argument("--year", type=int, default=2022, help="Vehicle model year.")
    parser.add_argument("--city-tier", default="tier_1", choices=["tier_1", "tier_2", "tier_3"], help="City tier.")
    parser.add_argument("--part", default="door", help="Damaged vehicle part.")
    parser.add_argument("--damage-type", default="dent", help="Damage type.")
    parser.add_argument("--severity", default="moderate", choices=["minor", "moderate", "severe"], help="Severity.")
    parser.add_argument("--area-ratio", type=float, default=0.12, help="Damage area ratio.")
    parser.add_argument("--model-path", type=Path, default=None, help="Optional cost_model.joblib override.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for quick single-damage cost prediction."""
    args = parse_args(argv)
    result = predict_cost(
        vehicle_info={"make": args.make, "model": args.model, "year": args.year},
        detections=[
            {
                "part": args.part,
                "damage_type": args.damage_type,
                "severity": args.severity,
                "area_ratio": args.area_ratio,
            }
        ],
        city_tier=args.city_tier,
        model_path=args.model_path,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
