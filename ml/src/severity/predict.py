"""Combined classifier + rules severity prediction with safe rule fallback."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image

from ml.src.dataset.constants import PROJECT_ROOT
from ml.src.severity.dataset import build_transforms
from ml.src.severity.evaluate import DEFAULT_SEVERITY_WEIGHTS, load_severity_checkpoint
from ml.src.severity.rules import (
    DEFAULT_SEVERITY_CONFIG,
    load_severity_config,
    rule_severity,
    rule_severity_distribution,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

CropInput = Union[np.ndarray, Image.Image, Path, str, None]


def _to_pil_rgb(damage_crop: CropInput) -> Optional[Image.Image]:
    """Convert an image path, PIL Image, or OpenCV BGR ndarray into an RGB PIL Image."""
    if damage_crop is None:
        return None
    if isinstance(damage_crop, (str, Path)):
        crop_path = Path(damage_crop)
        if not crop_path.is_file():
            raise FileNotFoundError(f"Damage crop image not found: {crop_path}")
        with Image.open(crop_path) as img:
            return img.convert("RGB")
    if isinstance(damage_crop, Image.Image):
        return damage_crop.convert("RGB")
    if isinstance(damage_crop, np.ndarray):
        if damage_crop.size == 0:
            return None
        if damage_crop.ndim == 2:
            return Image.fromarray(damage_crop).convert("RGB")
        rgb = cv2.cvtColor(damage_crop, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    raise TypeError(f"Unsupported damage_crop type: {type(damage_crop).__name__}")


def _resolve_weights_path(cfg: dict[str, Any], weights_path: Optional[Path]) -> Path:
    if weights_path is not None:
        return weights_path
    cfg_path = Path(cfg["training"]["weights_path"])
    return cfg_path if cfg_path.is_absolute() else (PROJECT_ROOT / cfg_path)


def get_severity(
    damage_crop: CropInput,
    damage_type: str,
    area_ratio: float,
    confidence: float = 1.0,
    count: int = 1,
    model: Optional[torch.nn.Module] = None,
    weights_path: Optional[Path] = DEFAULT_SEVERITY_WEIGHTS,
    config_path: Path = DEFAULT_SEVERITY_CONFIG,
    device: Optional[str] = None,
) -> tuple[str, float]:
    """Predict `(severity_label, confidence)` combining EfficientNet-B0 and YAML rules.

    Falls back cleanly to rule-based severity if `weights_path` does not exist
    (or if `damage_crop` is empty/None).
    """
    cfg = load_severity_config(config_path)
    classes: tuple[str, ...] = tuple(cfg["severity_classes"])
    inf_cfg = cfg["inference"]
    cls_weight = float(inf_cfg["classifier_weight"])
    rule_weight = float(inf_cfg["rule_weight"])
    fallback_to_rules = bool(inf_cfg.get("fallback_to_rules", True))

    rule_probs, _rule_score = rule_severity_distribution(
        damage_type=damage_type,
        area_ratio=area_ratio,
        confidence=confidence,
        count=count,
        config=cfg,
    )

    pil_crop = _to_pil_rgb(damage_crop)
    resolved_weights = _resolve_weights_path(cfg, weights_path)

    clf_probs: Optional[dict[str, float]] = None
    if pil_crop is not None:
        if model is not None:
            target_device = torch.device(device) if device else next(model.parameters()).device
            img_size = int(cfg["training"]["img_size"])
            active_classes = classes
            loaded_model = model
            loaded_model.eval()
        elif resolved_weights.is_file():
            target_device = torch.device(device) if device else torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            loaded_model, active_classes, img_size = load_severity_checkpoint(
                resolved_weights, device=target_device
            )
        else:
            loaded_model = None
            active_classes = classes
            img_size = int(cfg["training"]["img_size"])
            if not fallback_to_rules:
                raise FileNotFoundError(f"Severity model weights missing: {resolved_weights}")
            logger.debug("Severity weights not found at %s; falling back to rules.", resolved_weights)

        if loaded_model is not None:
            transform = build_transforms(img_size=img_size, is_train=False)
            tensor = transform(pil_crop).unsqueeze(0).to(target_device)
            with torch.no_grad():
                logits = loaded_model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
            clf_probs = {cls_name: float(p) for cls_name, p in zip(active_classes, probs)}

    if clf_probs is None:
        rule_label, _ = rule_severity(
            damage_type=damage_type,
            area_ratio=area_ratio,
            confidence=confidence,
            count=count,
            config=cfg,
        )
        return rule_label, round(float(rule_probs[rule_label]), 4)

    weight_sum = max(1e-6, cls_weight + rule_weight)
    combined = {
        cls_name: (cls_weight * clf_probs.get(cls_name, 0.0) + rule_weight * rule_probs.get(cls_name, 0.0))
        / weight_sum
        for cls_name in classes
    }
    best_label = max(classes, key=lambda c: combined[c])
    return best_label, round(float(combined[best_label]), 4)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for severity prediction."""
    parser = argparse.ArgumentParser(description="Predict damage severity from crop + metadata.")
    parser.add_argument("--image", type=Path, default=None, help="Path to cropped damage image.")
    parser.add_argument("--damage-type", required=True, help="Damage class (e.g. scratch, dent).")
    parser.add_argument("--area-ratio", type=float, required=True, help="Damage area ratio in [0, 1].")
    parser.add_argument("--confidence", type=float, default=1.0, help="Detector confidence in [0, 1].")
    parser.add_argument("--count", type=int, default=1, help="Number of damages detected in image.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_SEVERITY_WEIGHTS, help="Classifier checkpoint path.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SEVERITY_CONFIG, help="Path to severity.yaml.")
    parser.add_argument("--device", default=None, help="Device override (cuda, cpu).")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for combined severity prediction."""
    args = parse_args(argv)
    label, conf = get_severity(
        damage_crop=args.image,
        damage_type=args.damage_type,
        area_ratio=args.area_ratio,
        confidence=args.confidence,
        count=args.count,
        weights_path=args.weights,
        config_path=args.config,
        device=args.device,
    )
    print(json.dumps({"severity": label, "confidence": conf}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
