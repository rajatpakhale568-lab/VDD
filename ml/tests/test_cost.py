"""Pytest suite for Phase 4 cost estimation (rules, decision, synth, train, SHAP, predict)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml.src.cost.decision import decide_repair_or_replace
from ml.src.cost.explain import explain_cost_model
from ml.src.cost.features import engineer_cost_features
from ml.src.cost.predict import predict_cost
from ml.src.cost.rules_engine import calculate_single_damage_cost
from ml.src.cost.synth_data import generate_synthetic_cost_data
from ml.src.cost.train import train_cost_model


def test_decision_repair_vs_replace() -> None:
    dec1, _ = decide_repair_or_replace("windshield", "glass_shatter", "minor", 0.05)
    assert dec1 == "replace"

    dec2, _ = decide_repair_or_replace("door", "dent", "severe", 0.22)
    assert dec2 == "replace"

    dec3, _ = decide_repair_or_replace("door", "scratch", "minor", 0.04)
    assert dec3 == "repair"


def test_rules_engine_known_inputs_and_monotonicity() -> None:
    minor_hatch = calculate_single_damage_cost(
        make="maruti",
        model="swift",
        year=2022,
        part="door",
        damage_type="scratch",
        severity="minor",
        area_ratio=0.04,
        city_tier="tier_1",
    )
    severe_hatch = calculate_single_damage_cost(
        make="maruti",
        model="swift",
        year=2022,
        part="door",
        damage_type="dent",
        severity="severe",
        area_ratio=0.25,
        city_tier="tier_1",
    )
    severe_luxury = calculate_single_damage_cost(
        make="bmw",
        model="3_series",
        year=2022,
        part="door",
        damage_type="dent",
        severity="severe",
        area_ratio=0.25,
        city_tier="tier_1",
    )
    windshield = calculate_single_damage_cost(
        make="hyundai",
        model="creta",
        year=2023,
        part="windshield",
        damage_type="glass_shatter",
        severity="moderate",
        area_ratio=0.15,
        city_tier="tier_2",
    )

    assert severe_hatch["total_cost"] > minor_hatch["total_cost"]
    assert severe_luxury["total_cost"] > severe_hatch["total_cost"]
    assert windshield["paint_cost"] == 0.0
    assert windshield["decision"] == "replace"
    assert windshield["gst"] == pytest.approx(round(windshield["subtotal"] * 0.18, 2), abs=0.02)


def test_predict_cost_sanity_and_same_part_deduplication(tmp_path: Path) -> None:
    missing_model = tmp_path / "no_model.joblib"

    minor_res = predict_cost(
        vehicle_info={"make": "maruti", "model": "swift", "year": 2022},
        detections=[{"part": "bumper", "damage_type": "scratch", "severity": "minor", "area_ratio": 0.04}],
        city_tier="tier_1",
        model_path=missing_model,
    )
    severe_res = predict_cost(
        vehicle_info={"make": "maruti", "model": "swift", "year": 2022},
        detections=[{"part": "bumper", "damage_type": "crack", "severity": "severe", "area_ratio": 0.30}],
        city_tier="tier_1",
        model_path=missing_model,
    )
    luxury_res = predict_cost(
        vehicle_info={"make": "mercedes", "model": "c_class", "year": 2022},
        detections=[{"part": "bumper", "damage_type": "crack", "severity": "severe", "area_ratio": 0.30}],
        city_tier="tier_1",
        model_path=missing_model,
    )

    for res in (minor_res, severe_res, luxury_res):
        assert {
            "currency",
            "vehicle",
            "city_tier",
            "decision",
            "parts_cost",
            "labour_cost",
            "paint_cost",
            "gst",
            "total",
            "total_min",
            "total_max",
            "breakdown",
        }.issubset(res.keys())
        assert res["total_min"] <= res["total"] <= res["total_max"]
        item = res["breakdown"][0]
        assert {"parts", "labour", "paint", "gst", "total", "decision"}.issubset(item.keys())

    assert severe_res["total"] > minor_res["total"]
    assert luxury_res["total"] > severe_res["total"]

    # Two damages on the SAME door: paint must only be charged once and secondary labour discounted
    single_door = predict_cost(
        vehicle_info={"make": "hyundai", "model": "i20", "year": 2021},
        detections=[{"part": "door", "damage_type": "dent", "severity": "moderate", "area_ratio": 0.12}],
        city_tier="tier_1",
        model_path=missing_model,
    )
    double_door = predict_cost(
        vehicle_info={"make": "hyundai", "model": "i20", "year": 2021},
        detections=[
            {"part": "door", "damage_type": "dent", "severity": "moderate", "area_ratio": 0.12},
            {"part": "door", "damage_type": "scratch", "severity": "minor", "area_ratio": 0.04},
        ],
        city_tier="tier_1",
        model_path=missing_model,
    )
    assert double_door["paint_cost"] == pytest.approx(single_door["paint_cost"], abs=0.05)
    assert double_door["breakdown"][1]["deduplicated"] is True


def test_synth_train_explain_and_predict_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "synth.csv"
    model_path = tmp_path / "cost_model.joblib"
    reports_dir = tmp_path / "reports"

    generate_synthetic_cost_data(num_rows=400, seed=42, output_csv=csv_path)
    df = pd.read_csv(csv_path)
    assert len(df) == 400
    expected_cols = {
        "make",
        "model",
        "segment",
        "year",
        "part",
        "damage_type",
        "severity",
        "area_ratio",
        "city_tier",
        "decision",
        "parts_cost",
        "labour_cost",
        "paint_cost",
        "total_cost",
    }
    assert expected_cols.issubset(set(df.columns))

    feat_df = engineer_cost_features(df.head(5))
    assert len(feat_df) == 5

    saved_model = train_cost_model(
        csv_path=csv_path,
        model_path=model_path,
        reports_dir=reports_dir,
        optuna_trials=2,
        cv_folds=3,
    )
    assert saved_model.is_file()
    assert (reports_dir / "cost_metrics.json").is_file()

    explain_cost_model(
        model_path=saved_model,
        csv_path=csv_path,
        reports_dir=reports_dir,
        sample_size=100,
    )
    assert (reports_dir / "shap_summary_bar.png").is_file()
    assert (reports_dir / "shap_summary_beeswarm.png").is_file()
    assert (reports_dir / "shap_importance.json").is_file()

    ml_res = predict_cost(
        vehicle_info={"make": "tata", "model": "nexon", "year": 2023},
        detections=[{"part": "fender", "damage_type": "dent", "severity": "moderate", "area_ratio": 0.10}],
        city_tier="tier_1",
        model_path=saved_model,
    )
    assert ml_res["model_used"] == "lightgbm_quantile"
    assert ml_res["total_min"] <= ml_res["total"] <= ml_res["total_max"]
