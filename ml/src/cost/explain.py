"""SHAP feature importance plots and summary for the trained LightGBM cost model."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ml.src.cost.decision import DEFAULT_PRICING_CONFIG, load_pricing_config
from ml.src.cost.features import engineer_cost_features
from ml.src.dataset.constants import PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def explain_cost_model(
    model_path: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    sample_size: int = 1000,
    seed: int = 42,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> Path:
    """Compute SHAP values on sampled data and save bar/beeswarm plots + JSON importance."""
    cfg = load_pricing_config(config_path)
    t_cfg = cfg["training"]

    resolved_model = model_path or (PROJECT_ROOT / t_cfg["model_path"])
    resolved_csv = csv_path or (PROJECT_ROOT / cfg["synthetic_data"]["output_csv"])
    out_dir = reports_dir or (PROJECT_ROOT / t_cfg["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not resolved_model.is_file():
        raise FileNotFoundError(f"Cost model not found: {resolved_model}")
    if not resolved_csv.is_file():
        raise FileNotFoundError(f"Cost dataset CSV not found: {resolved_csv}")

    bundle = joblib.load(resolved_model)
    preprocessor = bundle["preprocessor"]
    point_model = bundle["point_model"]
    feature_names = list(bundle["feature_names"])

    df = pd.read_csv(resolved_csv)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed)

    X_feat = engineer_cost_features(df, config=cfg)
    X_enc = preprocessor.transform(X_feat)
    X_df = pd.DataFrame(X_enc, columns=feature_names)

    explainer = shap.TreeExplainer(point_model)
    shap_values = explainer.shap_values(X_df)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # Mean absolute SHAP importance ranking
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    ranking = [
        {"feature": name, "mean_abs_shap": round(float(val), 2)}
        for name, val in sorted(zip(feature_names, mean_abs), key=lambda x: x[1], reverse=True)
    ]
    (out_dir / "shap_importance.json").write_text(json.dumps(ranking, indent=2), encoding="utf-8")

    # 1. Bar plot
    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_values, X_df, plot_type="bar", show=False)
    plt.title("SHAP Global Feature Importance (INR Cost Model)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Beeswarm plot
    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_values, X_df, show=False)
    plt.title("SHAP Feature Impact Distribution")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    logger.info("Saved SHAP plots and importance ranking -> %s", out_dir)
    return out_dir


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for SHAP explainability."""
    parser = argparse.ArgumentParser(description="Generate SHAP plots for trained cost model.")
    parser.add_argument("--model-path", type=Path, default=None, help="Path to cost_model.joblib.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to synthetic_costs.csv.")
    parser.add_argument("--reports-dir", type=Path, default=None, help="Output reports directory.")
    parser.add_argument("--sample-size", type=int, default=1000, help="Number of rows to explain.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--config", type=Path, default=DEFAULT_PRICING_CONFIG, help="Pricing YAML path.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for SHAP explainability."""
    args = parse_args(argv)
    explain_cost_model(
        model_path=args.model_path,
        csv_path=args.csv,
        reports_dir=args.reports_dir,
        sample_size=args.sample_size,
        seed=args.seed,
        config_path=args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
