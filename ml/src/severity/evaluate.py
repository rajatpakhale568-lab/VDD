"""Evaluate the trained EfficientNet-B0 severity classifier on the test split.

Outputs:
- `ml/reports/severity_metrics.json`: accuracy, weighted F1, macro F1,
  per-class precision/recall/F1, and confusion matrix.
- `ml/reports/severity_confusion_matrix.png`: confusion matrix heatmap.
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
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from ml.src.dataset.constants import ML_ROOT
from ml.src.severity.dataset import SEVERITY_CLASSES, SeverityCropDataset, build_transforms
from ml.src.severity.make_crops import DEFAULT_SEVERITY_DATA_DIR
from ml.src.severity.train import build_severity_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_SEVERITY_WEIGHTS: Path = ML_ROOT / "models" / "severity_best.pt"
DEFAULT_REPORTS_DIR: Path = ML_ROOT / "reports"


def load_severity_checkpoint(
    weights_path: Path,
    device: Optional[torch.device] = None,
) -> tuple[torch.nn.Module, tuple[str, ...], int]:
    """Load a saved severity checkpoint and return `(model, class_names, img_size)`."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Severity checkpoint not found: {weights_path}")

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=target_device, weights_only=True)
    class_names = tuple(ckpt.get("class_names", SEVERITY_CLASSES))
    img_size = int(ckpt.get("img_size", 224))

    model = build_severity_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, class_names, img_size


def compute_severity_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: tuple[str, ...] = SEVERITY_CLASSES,
) -> dict[str, Any]:
    """Compute accuracy, weighted F1, per-class precision/recall, and confusion matrix."""
    labels_idx = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) if y_true else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0

    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": round(float(cls_rep[name]["precision"]), 4),
            "recall": round(float(cls_rep[name]["recall"]), 4),
            "f1": round(float(cls_rep[name]["f1-score"]), 4),
            "support": int(cls_rep[name]["support"]),
        }
        for name in class_names
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()

    return {
        "accuracy": round(acc, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "class_names": list(class_names),
        "num_samples": len(y_true),
    }


def save_severity_confusion_matrix(
    cm_matrix: list[list[int]],
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save a heatmap PNG of the severity confusion matrix."""
    arr = np.array(cm_matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Severity Classifier Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_severity_classifier(
    weights_path: Path = DEFAULT_SEVERITY_WEIGHTS,
    data_dir: Path = DEFAULT_SEVERITY_DATA_DIR,
    split: str = "test",
    batch_size: int = 32,
    num_workers: int = 2,
    csv_path: Optional[Path] = None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    device_override: Optional[str] = None,
) -> dict[str, Any]:
    """Run evaluation on `split` and save `severity_metrics.json` and confusion matrix plot."""
    device = torch.device(device_override) if device_override else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, class_names, img_size = load_severity_checkpoint(weights_path, device=device)

    dataset = SeverityCropDataset(
        data_dir=data_dir,
        split=split,
        classes=class_names,
        transform=build_transforms(img_size=img_size, is_train=False),
        csv_path=csv_path,
    )
    if len(dataset) == 0:
        raise ValueError(f"No evaluation samples found for split='{split}' under {data_dir}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(targets.tolist())

    payload = compute_severity_metrics(y_true, y_pred, class_names=class_names)
    payload["weights"] = str(weights_path)
    payload["split"] = split

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "severity_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_severity_confusion_matrix(
        payload["confusion_matrix"],
        payload["class_names"],
        reports_dir / "severity_confusion_matrix.png",
    )

    logger.info(
        "Severity evaluation (%s) | accuracy=%.4f | weighted_f1=%.4f | macro_f1=%.4f",
        split,
        payload["accuracy"],
        payload["weighted_f1"],
        payload["macro_f1"],
    )
    return payload


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for severity evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate EfficientNet-B0 severity classifier.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_SEVERITY_WEIGHTS, help="Checkpoint path.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SEVERITY_DATA_DIR, help="Severity dataset dir.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to evaluate.")
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional labels_verified.csv path.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Reports output directory.")
    parser.add_argument("--device", default=None, help="Device override (cuda, cpu).")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for severity evaluation."""
    args = parse_args(argv)
    evaluate_severity_classifier(
        weights_path=args.weights,
        data_dir=args.data_dir,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        csv_path=args.csv,
        reports_dir=args.reports_dir,
        device_override=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
