"""Evaluate a trained YOLOv8 model on the test split and save metrics & plots.

Outputs:
- `ml/reports/detection_metrics.json`: mAP@50, mAP@50-95, precision, recall, F1,
  per-class AP/precision/recall/F1, and confusion matrix.
- `ml/reports/confusion_matrix.png`: heatmap visualization.
- `ml/reports/per_class_ap50.png`: per-class AP@50 bar chart with 0.70 target line.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from ultralytics import YOLO

from ml.src.dataset.constants import DAMAGE_CLASSES, DATA_YAML_PATH, ML_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS_PATH: Path = ML_ROOT / "models" / "yolov8_damage_best.pt"
DEFAULT_REPORTS_DIR: Path = ML_ROOT / "reports"


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 score safely from precision and recall."""
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def extract_metrics_payload(val_results: Any, class_names: dict[int, str]) -> dict[str, Any]:
    """Extract structured evaluation metrics and confusion matrix from Ultralytics ValResults."""
    box = val_results.box
    map50 = float(getattr(box, "map50", 0.0))
    map50_95 = float(getattr(box, "map", 0.0))
    mean_p = float(getattr(box, "mp", 0.0))
    mean_r = float(getattr(box, "mr", 0.0))
    overall_f1 = compute_f1(mean_p, mean_r)

    ap50_arr = list(getattr(box, "ap50", []))
    ap_arr = list(getattr(box, "ap", []))
    p_arr = list(getattr(box, "p", []))
    r_arr = list(getattr(box, "r", []))
    ap_class_index = list(getattr(box, "ap_class_index", []))

    per_class: dict[str, dict[str, float]] = {}
    for pos, cls_idx in enumerate(ap_class_index):
        cls_name = class_names.get(int(cls_idx), f"class_{cls_idx}")
        p_val = float(p_arr[pos]) if pos < len(p_arr) else 0.0
        r_val = float(r_arr[pos]) if pos < len(r_arr) else 0.0
        ap50_val = float(ap50_arr[pos]) if pos < len(ap50_arr) else 0.0
        ap_val = float(ap_arr[pos]) if pos < len(ap_arr) else 0.0
        per_class[cls_name] = {
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1": round(compute_f1(p_val, r_val), 4),
            "ap50": round(ap50_val, 4),
            "ap50_95": round(ap_val, 4),
        }

    cm_obj = getattr(val_results, "confusion_matrix", None)
    cm_matrix = cm_obj.matrix.tolist() if (cm_obj is not None and hasattr(cm_obj, "matrix")) else []

    return {
        "mAP@50": round(map50, 4),
        "mAP@50-95": round(map50_95, 4),
        "precision": round(mean_p, 4),
        "recall": round(mean_r, 4),
        "f1": round(overall_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm_matrix,
        "class_names": [class_names[i] for i in sorted(class_names.keys())],
    }


def save_confusion_matrix_plot(
    cm_matrix: list[list[float]],
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save an annotated confusion matrix heatmap PNG."""
    if not cm_matrix:
        return
    arr = np.array(cm_matrix, dtype=float)
    labels = list(class_names)
    if arr.shape[0] == len(labels) + 1:
        labels.append("background")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        arr,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.set_title("YOLOv8 Damage Detection Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_per_class_ap_plot(
    per_class: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    """Save a bar chart comparing per-class AP@50 against the 0.70 target."""
    if not per_class:
        return
    names = list(per_class.keys())
    ap50_vals = [per_class[n]["ap50"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(names, ap50_vals, color="#1E40AF", alpha=0.88)
    ax.axhline(0.70, color="#10B981", linestyle="--", linewidth=1.5, label="Target mAP@50 (0.70)")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AP@50")
    ax.set_title("Per-Class AP@50 on Test Split")
    ax.legend()
    plt.xticks(rotation=20)
    for bar, val in zip(bars, ap50_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_detector(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 16,
    conf: float = 0.001,
    iou: float = 0.6,
    device: str = "",
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Run Ultralytics validation on `split`, write JSON metrics and summary plots."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))

    val_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "batch": batch,
        "conf": conf,
        "iou": iou,
        "plots": True,
        "project": str(reports_dir / "ultralytics_val"),
        "name": split,
        "exist_ok": True,
    }
    if device.strip():
        val_kwargs["device"] = device.strip()

    logger.info("Evaluating %s on split='%s' ...", weights_path, split)
    val_results = model.val(**val_kwargs)

    raw_names = getattr(model, "names", None) or {i: n for i, n in enumerate(DAMAGE_CLASSES)}
    class_names = {int(k): str(v) for k, v in raw_names.items()}
    payload = extract_metrics_payload(val_results, class_names)
    payload["weights"] = str(weights_path)
    payload["split"] = split

    metrics_path = reports_dir / "detection_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_confusion_matrix_plot(
        payload["confusion_matrix"],
        payload["class_names"],
        reports_dir / "confusion_matrix.png",
    )
    save_per_class_ap_plot(payload["per_class"], reports_dir / "per_class_ap50.png")

    logger.info(
        "Evaluation complete | mAP@50=%.4f | mAP@50-95=%.4f | P=%.4f | R=%.4f | F1=%.4f",
        payload["mAP@50"],
        payload["mAP@50-95"],
        payload["precision"],
        payload["recall"],
        payload["f1"],
    )
    logger.info("Saved metrics and plots to %s", reports_dir)
    return payload


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model on test split.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Path to trained .pt or .onnx weights.")
    parser.add_argument("--data", type=Path, default=DATA_YAML_PATH, help="Path to data.yaml.")
    parser.add_argument("--split", default="test", choices=["val", "test", "train"], help="Dataset split to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold for mAP evaluation.")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold.")
    parser.add_argument("--device", default="", help="Device override (e.g. 0, cpu).")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Output reports directory.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for model evaluation."""
    args = parse_args(argv)
    evaluate_detector(
        weights_path=args.weights,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        reports_dir=args.reports_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
