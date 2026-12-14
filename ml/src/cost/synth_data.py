"""Generate a seeded synthetic INR repair cost dataset using `rules_engine.py`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.src.cost.decision import DEFAULT_PRICING_CONFIG, load_pricing_config
from ml.src.cost.rules_engine import calculate_single_damage_cost
from ml.src.dataset.constants import PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Part-aware realistic damage type sampling weights
PART_DAMAGE_CANDIDATES: dict[str, tuple[list[str], list[float]]] = {
    "windshield": (["glass_shatter", "crack", "scratch"], [0.60, 0.30, 0.10]),
    "headlight": (["lamp_broken", "crack", "scratch"], [0.70, 0.20, 0.10]),
    "taillight": (["lamp_broken", "crack", "scratch"], [0.70, 0.20, 0.10]),
    "wheel": (["tire_flat", "dent", "scratch", "crack"], [0.65, 0.15, 0.10, 0.10]),
    "default": (["scratch", "dent", "crack", "lamp_broken", "glass_shatter"], [0.40, 0.38, 0.16, 0.03, 0.03]),
}


def _collect_vehicle_catalog(cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Flatten `make_model_segments` into `(make, model, segment)` tuples."""
    catalog: list[tuple[str, str, str]] = []
    for make, models in cfg["make_model_segments"].items():
        for model, segment in models.items():
            if model == "default":
                continue
            catalog.append((make, model, segment))
    return catalog


def generate_synthetic_cost_data(
    num_rows: Optional[int] = None,
    seed: Optional[int] = None,
    output_csv: Optional[Path] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> Path:
    """Generate synthetic vehicle damage repair cost rows and save to CSV."""
    cfg = load_pricing_config(config_path)
    s_cfg = cfg["synthetic_data"]

    total_rows = int(num_rows if num_rows is not None else s_cfg["num_rows"])
    rng_seed = int(seed if seed is not None else s_cfg["seed"])
    year_min = int(s_cfg["year_min"])
    year_max = int(s_cfg["year_max"])
    noise_std = float(s_cfg["market_noise_std"])
    gst_rate = float(cfg["gst_rate"])

    out_path = output_csv or (PROJECT_ROOT / s_cfg["output_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(rng_seed)
    vehicles = _collect_vehicle_catalog(cfg)
    parts = [p for p in cfg["parts"].keys() if p != "default_part"]
    severities = ["minor", "moderate", "severe"]
    sev_probs = [0.42, 0.38, 0.20]
    city_tiers = list(cfg["city_tiers"])
    tier_probs = [0.45, 0.35, 0.20]

    area_ranges = {
        "minor": (0.01, 0.12),
        "moderate": (0.06, 0.28),
        "severe": (0.14, 0.55),
    }

    records: list[dict[str, Any]] = []
    vehicle_indices = rng.integers(0, len(vehicles), size=total_rows)
    part_indices = rng.integers(0, len(parts), size=total_rows)
    years = rng.integers(year_min, year_max + 1, size=total_rows)
    chosen_sevs = rng.choice(severities, size=total_rows, p=sev_probs)
    chosen_tiers = rng.choice(city_tiers, size=total_rows, p=tier_probs)

    # Correlated shop-level noise + independent line-item variation
    shop_noise = np.exp(rng.normal(0.0, noise_std * 0.75, size=total_rows))
    parts_noise = shop_noise * np.exp(rng.normal(0.0, noise_std * 0.5, size=total_rows))
    labour_noise = shop_noise * np.exp(rng.normal(0.0, noise_std * 0.6, size=total_rows))
    paint_noise = shop_noise * np.exp(rng.normal(0.0, noise_std * 0.5, size=total_rows))

    for i in range(total_rows):
        make, model, segment = vehicles[int(vehicle_indices[i])]
        part = parts[int(part_indices[i])]
        severity = str(chosen_sevs[i])
        city_tier = str(chosen_tiers[i])
        year = int(years[i])

        dmg_choices, dmg_probs = PART_DAMAGE_CANDIDATES.get(part, PART_DAMAGE_CANDIDATES["default"])
        damage_type = str(rng.choice(dmg_choices, p=dmg_probs))

        lo_area, hi_area = area_ranges[severity]
        area_ratio = round(float(rng.uniform(lo_area, hi_area)), 4)

        base = calculate_single_damage_cost(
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

        p_cost = round(base["parts_cost"] * float(parts_noise[i]), 2)
        l_cost = round(base["labour_cost"] * float(labour_noise[i]), 2)
        pt_cost = round(base["paint_cost"] * float(paint_noise[i]), 2)
        subtotal = p_cost + l_cost + pt_cost
        total_cost = round(subtotal * (1.0 + gst_rate), 2)

        records.append(
            {
                "make": make,
                "model": model,
                "segment": segment,
                "year": year,
                "part": part,
                "damage_type": damage_type,
                "severity": severity,
                "area_ratio": area_ratio,
                "city_tier": city_tier,
                "decision": base["decision"],
                "parts_cost": p_cost,
                "labour_cost": l_cost,
                "paint_cost": pt_cost,
                "total_cost": total_cost,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(out_path, index=False)
    logger.info("Generated %d synthetic cost rows -> %s", len(df), out_path)
    return out_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for synthetic cost dataset generation."""
    parser = argparse.ArgumentParser(description="Generate synthetic vehicle repair cost dataset.")
    parser.add_argument("--num-rows", type=int, default=None, help="Number of rows to generate (default from pricing.yaml).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_PRICING_CONFIG, help="Pricing YAML config path.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for synthetic data generation."""
    args = parse_args(argv)
    generate_synthetic_cost_data(
        num_rows=args.num_rows,
        seed=args.seed,
        output_csv=args.output,
        config_path=args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
