"""Train LightGBM repair cost point & quantile models with Optuna tuning and 5-fold CV."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, train_test_split

from ml.src.cost.decision import DEFAULT_PRICING_CONFIG, load_pricing_config
from ml.src.cost.features import ALL_MODEL_FEATURES, build_feature_preprocessor, engineer_cost_features
from ml.src.dataset.constants import PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and MAPE (%) for regression predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    safe_true = np.where(np.abs(y_true) < 1e-6, 1e-6, y_true)
    mape = float(mean_absolute_percentage_error(safe_true, y_pred) * 100.0)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def _tune_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    """Run Optuna study to find LightGBM hyperparameters minimizing validation RMSE."""
    if n_trials <= 0:
        return {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "max_depth": 8,
            "min_child_samples": 20,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        }

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 24, 96),
            "max_depth": trial.suggest_int("max_depth", 5, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = LGBMRegressor(objective="regression", **params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        return float(root_mean_squared_error(y_val, preds))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params)


def train_cost_model(
    csv_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
    optuna_trials: Optional[int] = None,
    cv_folds: Optional[int] = None,
    config_path: Path = DEFAULT_PRICING_CONFIG,
) -> Path:
    """Train LightGBM point + quantile models, evaluate 5-fold CV & test split, and save bundle."""
    cfg = load_pricing_config(config_path)
    t_cfg = cfg["training"]

    data_csv = csv_path or (PROJECT_ROOT / cfg["synthetic_data"]["output_csv"])
    if not data_csv.is_file():
        raise FileNotFoundError(
            f"Cost dataset CSV not found at {data_csv}. Run synth_data.py first."
        )

    out_model = model_path or (PROJECT_ROOT / t_cfg["model_path"])
    out_reports = reports_dir or (PROJECT_ROOT / t_cfg["reports_dir"])
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    seed = int(t_cfg["seed"])
    test_size = float(t_cfg["test_size"])
    val_size = float(t_cfg["val_size"])
    n_folds = int(cv_folds if cv_folds is not None else t_cfg["cv_folds"])
    n_trials = int(optuna_trials if optuna_trials is not None else t_cfg["optuna_trials"])
    alpha_low = float(t_cfg["quantile_alphas"]["low"])
    alpha_high = float(t_cfg["quantile_alphas"]["high"])

    df = pd.read_csv(data_csv)
    X_raw = engineer_cost_features(df, config=cfg)
    y = df["total_cost"].to_numpy(dtype=float)

    strat_col = df["segment"].astype(str) if df["segment"].nunique() > 1 else None
    X_tv, X_test, y_tv, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=strat_col,
    )
    rel_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv,
        y_tv,
        test_size=rel_val_size,
        random_state=seed,
    )

    tune_prep = build_feature_preprocessor()
    X_tr_enc = tune_prep.fit_transform(X_train)
    X_val_enc = tune_prep.transform(X_val)

    logger.info(
        "Tuning LightGBM with Optuna (%d trials) | train=%d val=%d test=%d ...",
        n_trials,
        len(X_train),
        len(X_val),
        len(X_test),
    )
    best_params = _tune_hyperparameters(X_tr_enc, y_train, X_val_enc, y_val, n_trials=n_trials, seed=seed)

    # 5-fold cross-validation on train+val
    kf = KFold(n_splits=max(2, n_folds), shuffle=True, random_state=seed)
    cv_metrics_list: list[dict[str, float]] = []
    for fold_tr_idx, fold_va_idx in kf.split(X_tv):
        fold_prep = build_feature_preprocessor()
        X_f_tr = fold_prep.fit_transform(X_tv.iloc[fold_tr_idx])
        X_f_va = fold_prep.transform(X_tv.iloc[fold_va_idx])
        fold_model = LGBMRegressor(
            objective="regression",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            **best_params,
        )
        fold_model.fit(X_f_tr, y_tv[fold_tr_idx])
        fold_preds = np.maximum(0.0, fold_model.predict(X_f_va))
        cv_metrics_list.append(compute_regression_metrics(y_tv[fold_va_idx], fold_preds))

    cv_summary = {
        metric: round(float(np.mean([m[metric] for m in cv_metrics_list])), 4)
        for metric in ("mae", "rmse", "r2", "mape_pct")
    }

    # Final fit on full train+val for point + lower/upper quantile models
    final_prep = build_feature_preprocessor()
    X_tv_enc = final_prep.fit_transform(X_tv)
    X_test_enc = final_prep.transform(X_test)

    point_model = LGBMRegressor(
        objective="regression",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **best_params,
    )
    low_model = LGBMRegressor(
        objective="quantile",
        alpha=alpha_low,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **best_params,
    )
    high_model = LGBMRegressor(
        objective="quantile",
        alpha=alpha_high,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **best_params,
    )

    point_model.fit(X_tv_enc, y_tv)
    low_model.fit(X_tv_enc, y_tv)
    high_model.fit(X_tv_enc, y_tv)

    test_pred = np.maximum(0.0, point_model.predict(X_test_enc))
    test_low = np.minimum(test_pred, np.maximum(0.0, low_model.predict(X_test_enc)))
    test_high = np.maximum(test_pred, np.maximum(0.0, high_model.predict(X_test_enc)))

    test_metrics = compute_regression_metrics(y_test, test_pred)
    coverage = float(np.mean((y_test >= test_low) & (y_test <= test_high)))
    test_metrics["interval_coverage"] = round(coverage, 4)

    metrics_payload = {
        "cv_folds": n_folds,
        "cv_mean": cv_summary,
        "test": test_metrics,
        "quantile_alphas": {"low": alpha_low, "high": alpha_high},
        "best_params": best_params,
    }

    bundle = {
        "preprocessor": final_prep,
        "point_model": point_model,
        "low_model": low_model,
        "high_model": high_model,
        "feature_names": ALL_MODEL_FEATURES,
        "best_params": best_params,
        "metrics": metrics_payload,
    }
    joblib.dump(bundle, out_model)
    (out_reports / "cost_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    logger.info("5-fold CV mean -> %s", cv_summary)
    logger.info("Test metrics     -> %s", test_metrics)
    logger.info("Saved cost model bundle -> %s", out_model)
    return out_model


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for cost model training."""
    parser = argparse.ArgumentParser(description="Train LightGBM cost estimation models.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to synthetic_costs.csv.")
    parser.add_argument("--model-path", type=Path, default=None, help="Output joblib bundle path.")
    parser.add_argument("--reports-dir", type=Path, default=None, help="Output reports directory.")
    parser.add_argument("--trials", type=int, default=None, help="Optuna trial count override.")
    parser.add_argument("--cv-folds", type=int, default=None, help="Cross-validation fold count.")
    parser.add_argument("--config", type=Path, default=DEFAULT_PRICING_CONFIG, help="Pricing YAML path.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for cost model training."""
    args = parse_args(argv)
    train_cost_model(
        csv_path=args.csv,
        model_path=args.model_path,
        reports_dir=args.reports_dir,
        optuna_trials=args.trials,
        cv_folds=args.cv_folds,
        config_path=args.config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
