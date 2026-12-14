"""Feature engineering and scikit-learn preprocessing for repair cost modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ml.src.cost.decision import DEFAULT_PRICING_CONFIG, load_pricing_config, normalize_token

CATEGORICAL_FEATURES: list[str] = [
    "make",
    "model",
    "segment",
    "part",
    "damage_type",
    "severity",
    "city_tier",
    "decision",
]

NUMERIC_FEATURES: list[str] = [
    "year",
    "vehicle_age",
    "area_ratio",
    "severity_ord",
    "segment_ord",
    "city_tier_ord",
    "is_replace",
    "is_paintable",
    "base_part_price",
]

ALL_MODEL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

SEVERITY_ORD_MAP: dict[str, int] = {"minor": 0, "moderate": 1, "severe": 2}
SEGMENT_ORD_MAP: dict[str, int] = {"hatchback": 0, "sedan": 1, "suv": 2, "luxury": 3}
TIER_ORD_MAP: dict[str, int] = {"tier_3": 0, "tier_2": 1, "tier_1": 2}


def engineer_cost_features(
    df: pd.DataFrame,
    config: Optional[dict[str, Any]] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> pd.DataFrame:
    """Add domain-engineered numeric and normalized categorical features for cost prediction."""
    cfg = config if config is not None else load_pricing_config(config_path)
    ref_year = int(cfg["reference_year"])
    parts_catalog: dict[str, dict[str, Any]] = cfg["parts"]
    default_part_cfg = parts_catalog["default_part"]

    out = df.copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(str).map(normalize_token)

    out["year"] = pd.to_numeric(out["year"], errors="coerce").fillna(ref_year).astype(int)
    out["area_ratio"] = pd.to_numeric(out["area_ratio"], errors="coerce").fillna(0.1).clip(0.0, 1.0)
    out["vehicle_age"] = (ref_year - out["year"]).clip(lower=0)
    out["severity_ord"] = out["severity"].map(SEVERITY_ORD_MAP).fillna(1).astype(int)
    out["segment_ord"] = out["segment"].map(SEGMENT_ORD_MAP).fillna(0).astype(int)
    out["city_tier_ord"] = out["city_tier"].map(TIER_ORD_MAP).fillna(2).astype(int)
    out["is_replace"] = (out["decision"] == "replace").astype(int)
    out["is_paintable"] = (
        out["part"]
        .map(lambda p: int(bool(parts_catalog.get(p, default_part_cfg)["paintable"])))
        .astype(int)
    )
    out["base_part_price"] = (
        out["part"]
        .map(lambda p: float(parts_catalog.get(p, default_part_cfg)["base_replace_price"]))
        .astype(float)
    )
    return out[ALL_MODEL_FEATURES]


def build_feature_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for categorical & numeric cost features."""
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("num", num_pipe, NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
