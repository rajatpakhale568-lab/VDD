"""Train YOLOv8 damage detection model from YAML config with CLI overrides.

Features:
- Reads defaults from `ml/configs/detection.yaml`.
- Supports CLI overrides for model variant, epochs, batch size, LR, seed, etc.
- Logs metrics to TensorBoard by default; enables W&B only when `USE_WANDB=true`
  or `--use-wandb` is set.
- Copies the best checkpoint (`best.pt`) to `ml/models/yolov8_damage_best.pt`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from ultralytics import YOLO, settings as ultralytics_settings

from ml.src.dataset.constants import ML_ROOT, PROJECT_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH: Path = ML_ROOT / "configs" / "detection.yaml"


def load_training_config(config_path: Path) -> dict[str, Any]:
    """Load YAML training configuration file into a dictionary."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Detection config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(cfg).__name__}")
    return cfg


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Merge non-None CLI flag overrides onto the YAML configuration."""
    merged = dict(cfg)
    override_keys = (
        "model",
        "data",
        "imgsz",
        "epochs",
        "batch",
        "lr0",
        "lrf",
        "patience",
        "seed",
        "device",
        "workers",
        "project",
        "name",
        "save_dir",
        "best_weights_name",
    )
    for key in override_keys:
        val = getattr(args, key, None)
        if val is not None:
            merged[key] = val

    if args.cos_lr is not None:
        merged["cos_lr"] = args.cos_lr
    if args.use_wandb is not None:
        merged["use_wandb"] = args.use_wandb
    return merged


def configure_tracking(use_wandb: bool) -> None:
    """Enable TensorBoard logging and optionally configure Weights & Biases."""
    env_wandb = os.getenv("USE_WANDB", "").strip().lower() in {"1", "true", "yes"}
    enable_wandb = bool(use_wandb or env_wandb)

    if enable_wandb and not os.getenv("WANDB_API_KEY", "").strip():
        logger.warning(
            "USE_WANDB is enabled but WANDB_API_KEY is not set; proceeding with TensorBoard only."
        )
        enable_wandb = False

    ultralytics_settings.update(
        {
            "tensorboard": True,
            "wandb": enable_wandb,
        }
    )
    logger.info("Experiment tracking -> TensorBoard: enabled | W&B: %s", enable_wandb)


def _resolve_repo_path(path_value: str | Path) -> Path:
    """Resolve a relative path against `PROJECT_ROOT` while leaving absolute paths intact."""
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def train_detector(cfg: dict[str, Any]) -> Path:
    """Run Ultralytics YOLOv8 training and copy `best.pt` to `ml/models/`."""
    configure_tracking(bool(cfg.get("use_wandb", False)))

    data_path = _resolve_repo_path(cfg["data"])
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found at {data_path}. Run Phase 1 split_data.py first."
        )

    model_ref = str(cfg.get("model", "yolov8s.pt"))
    logger.info("Loading pretrained model: %s", model_ref)
    model = YOLO(model_ref)

    train_kwargs: dict[str, Any] = {
        "data": str(data_path),
        "imgsz": int(cfg.get("imgsz", 640)),
        "epochs": int(cfg.get("epochs", 100)),
        "batch": int(cfg.get("batch", 16)),
        "lr0": float(cfg.get("lr0", 0.01)),
        "lrf": float(cfg.get("lrf", 0.01)),
        "cos_lr": bool(cfg.get("cos_lr", True)),
        "patience": int(cfg.get("patience", 20)),
        "seed": int(cfg.get("seed", 42)),
        "workers": int(cfg.get("workers", 4)),
        "project": str(_resolve_repo_path(cfg.get("project", "runs/detect"))),
        "name": str(cfg.get("name", "vdd_yolov8")),
        "hsv_h": float(cfg.get("hsv_h", 0.015)),
        "hsv_s": float(cfg.get("hsv_s", 0.7)),
        "hsv_v": float(cfg.get("hsv_v", 0.4)),
        "degrees": float(cfg.get("degrees", 10.0)),
        "translate": float(cfg.get("translate", 0.1)),
        "scale": float(cfg.get("scale", 0.5)),
        "shear": float(cfg.get("shear", 0.0)),
        "perspective": float(cfg.get("perspective", 0.0)),
        "flipud": float(cfg.get("flipud", 0.0)),
        "fliplr": float(cfg.get("fliplr", 0.5)),
        "mosaic": float(cfg.get("mosaic", 1.0)),
        "mixup": float(cfg.get("mixup", 0.1)),
        "exist_ok": True,
    }
    device = str(cfg.get("device", "")).strip()
    if device:
        train_kwargs["device"] = device

    logger.info(
        "Starting YOLOv8 training | imgsz=%d epochs=%d batch=%d lr0=%.4f cos_lr=%s patience=%d",
        train_kwargs["imgsz"],
        train_kwargs["epochs"],
        train_kwargs["batch"],
        train_kwargs["lr0"],
        train_kwargs["cos_lr"],
        train_kwargs["patience"],
    )
    results = model.train(**train_kwargs)

    run_save_dir = Path(getattr(results, "save_dir", Path(train_kwargs["project"]) / train_kwargs["name"]))
    best_pt_src = run_save_dir / "weights" / "best.pt"
    if not best_pt_src.is_file():
        last_pt_src = run_save_dir / "weights" / "last.pt"
        if last_pt_src.is_file():
            best_pt_src = last_pt_src
        else:
            raise FileNotFoundError(f"Trained weights not found under {run_save_dir / 'weights'}")

    models_dir = _resolve_repo_path(cfg.get("save_dir", "ml/models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    dest_weights = models_dir / str(cfg.get("best_weights_name", "yolov8_damage_best.pt"))
    shutil.copy2(best_pt_src, dest_weights)
    logger.info("Saved best checkpoint to %s", dest_weights)

    meta = {
        "model": model_ref,
        "data": str(data_path),
        "imgsz": train_kwargs["imgsz"],
        "epochs": train_kwargs["epochs"],
        "batch": train_kwargs["batch"],
        "seed": train_kwargs["seed"],
        "source_run_dir": str(run_save_dir),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = dest_weights.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest_weights


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments and optional config overrides."""
    parser = argparse.ArgumentParser(description="Train YOLOv8 vehicle damage detector.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to detection YAML config.")
    parser.add_argument("--model", default=None, help="Pretrained weights or YAML (e.g. yolov8s.pt, yolov8m.pt).")
    parser.add_argument("--data", default=None, help="Path to data.yaml.")
    parser.add_argument("--imgsz", type=int, default=None, help="Input image size.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=None, help="Batch size.")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=None, help="Final OneCycle/cosine LR multiplier.")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--device", default=None, help="Training device (e.g. 0, cpu).")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader worker count.")
    parser.add_argument("--project", default=None, help="Output project directory for Ultralytics runs.")
    parser.add_argument("--name", default=None, help="Run name.")
    parser.add_argument("--save-dir", default=None, help="Directory to save best.pt copy.")
    parser.add_argument("--best-weights-name", default=None, help="Filename for copied best weights.")
    parser.add_argument(
        "--cos-lr",
        dest="cos_lr",
        action="store_true",
        default=None,
        help="Enable cosine learning rate schedule.",
    )
    parser.add_argument(
        "--no-cos-lr",
        dest="cos_lr",
        action="store_false",
        help="Disable cosine learning rate schedule.",
    )
    parser.add_argument(
        "--use-wandb",
        dest="use_wandb",
        action="store_true",
        default=None,
        help="Enable Weights & Biases logging (requires WANDB_API_KEY).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for YOLOv8 training."""
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)
    base_cfg = load_training_config(args.config)
    final_cfg = apply_cli_overrides(base_cfg, args)
    train_detector(final_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
