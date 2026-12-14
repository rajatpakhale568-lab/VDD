"""Generate cropped damage images and weak severity labels into `ml/data/severity/`.

- Uses ground-truth YOLO boxes for `train`.
- Uses trained detector predictions for `val` and `test`.
- Assigns weak severity labels (`minor`, `moderate`, `severe`) using `rules.py`.
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import cv2
from tqdm import tqdm

from ml.src.dataset.constants import DAMAGE_CLASSES, IMAGE_EXTENSIONS, ML_ROOT, PROCESSED_DATA_DIR
from ml.src.detection.infer import DEFAULT_WEIGHTS_PATH, load_detector, predict_image
from ml.src.severity.rules import DEFAULT_SEVERITY_CONFIG, load_severity_config, rule_severity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_SEVERITY_DATA_DIR: Path = ML_ROOT / "data" / "severity"


def _read_gt_detections(label_path: Path, img_width: int, img_height: int) -> list[dict[str, Any]]:
    """Read YOLO ground-truth annotations into detection dicts matching `predict_image`."""
    if not label_path.is_file():
        return []
    detections: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        if cid < 0 or cid >= len(DAMAGE_CLASSES):
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = max(0.0, (cx - bw / 2.0) * img_width)
        y1 = max(0.0, (cy - bh / 2.0) * img_height)
        x2 = min(float(img_width), (cx + bw / 2.0) * img_width)
        y2 = min(float(img_height), (cy + bh / 2.0) * img_height)
        detections.append(
            {
                "damage_type": DAMAGE_CLASSES[cid],
                "confidence": 1.0,
                "bbox": [x1, y1, x2, y2],
                "area_ratio": max(0.0, min(1.0, bw * bh)),
            }
        )
    return detections


def extract_padded_crop(
    image: Any,
    bbox: list[float],
    padding_ratio: float,
    min_crop_size: int,
) -> Optional[Any]:
    """Crop a `[x1, y1, x2, y2]` region with relative padding; return `None` if too small."""
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    pad_x = box_w * padding_ratio
    pad_y = box_h * padding_ratio

    px1 = max(0, int(round(x1 - pad_x)))
    py1 = max(0, int(round(y1 - pad_y)))
    px2 = min(img_w, int(round(x2 + pad_x)))
    py2 = min(img_h, int(round(y2 + pad_y)))

    if (px2 - px1) < min_crop_size or (py2 - py1) < min_crop_size:
        return None
    return image[py1:py2, px1:px2]


def generate_severity_crops(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = DEFAULT_SEVERITY_DATA_DIR,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    config_path: Path = DEFAULT_SEVERITY_CONFIG,
    gt_splits: tuple[str, ...] = ("train",),
    device: Optional[str] = None,
) -> Path:
    """Create severity crop folders and `labels.csv` across `train`, `val`, `test`."""
    cfg = load_severity_config(config_path)
    classes: list[str] = list(cfg["severity_classes"])
    crop_cfg = cfg["crop_generation"]
    padding_ratio = float(crop_cfg["padding_ratio"])
    min_crop_size = int(crop_cfg["min_crop_size"])
    det_conf = float(crop_cfg["detector_conf"])
    det_iou = float(crop_cfg["detector_iou"])

    splits = ("train", "val", "test")
    for split in splits:
        for cls_name in classes:
            (output_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

    needs_detector = any(
        split not in gt_splits and (processed_dir / split / "images").is_dir()
        for split in splits
    )
    detector = load_detector(weights_path, device=device) if needs_detector else None

    rows: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()

    for split in splits:
        img_dir = processed_dir / split / "images"
        lbl_dir = processed_dir / split / "labels"
        if not img_dir.is_dir():
            logger.warning("Skipping missing split directory: %s", img_dir)
            continue

        use_gt = split in gt_splits
        image_paths = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for img_path in tqdm(image_paths, desc=f"Cropping {split}", unit="img"):
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            img_h, img_w = image.shape[:2]

            if use_gt:
                detections = _read_gt_detections(lbl_dir / f"{img_path.stem}.txt", img_w, img_h)
                bbox_source = "ground_truth"
            else:
                pred_payload = predict_image(
                    image_path=img_path,
                    model=detector,
                    conf=det_conf,
                    iou=det_iou,
                    device=device,
                )
                detections = pred_payload["detections"]
                bbox_source = "detector"

            damage_count = len(detections)
            if damage_count == 0:
                continue

            for idx, det in enumerate(detections):
                crop = extract_padded_crop(
                    image=image,
                    bbox=det["bbox"],
                    padding_ratio=padding_ratio,
                    min_crop_size=min_crop_size,
                )
                if crop is None:
                    continue

                severity_label, rule_score = rule_severity(
                    damage_type=det["damage_type"],
                    area_ratio=det["area_ratio"],
                    confidence=det["confidence"],
                    count=damage_count,
                    config=cfg,
                )
                crop_filename = f"{img_path.stem}_crop_{idx:02d}.jpg"
                crop_path = output_dir / split / severity_label / crop_filename
                cv2.imwrite(str(crop_path), crop)

                label_counts[f"{split}:{severity_label}"] += 1
                rows.append(
                    {
                        "crop_path": crop_path.relative_to(output_dir).as_posix(),
                        "split": split,
                        "source_image": img_path.name,
                        "damage_type": det["damage_type"],
                        "area_ratio": round(float(det["area_ratio"]), 6),
                        "confidence": round(float(det["confidence"]), 4),
                        "damage_count": damage_count,
                        "rule_score": rule_score,
                        "severity_label": severity_label,
                        "bbox_source": bbox_source,
                    }
                )

    csv_path = output_dir / "labels.csv"
    fieldnames = [
        "crop_path",
        "split",
        "source_image",
        "damage_type",
        "area_ratio",
        "confidence",
        "damage_count",
        "rule_score",
        "severity_label",
        "bbox_source",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Generated %d crops -> %s", len(rows), csv_path)
    logger.info("Split/severity distribution: %s", dict(label_counts))
    return csv_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for severity crop generation."""
    parser = argparse.ArgumentParser(description="Generate severity crops and weak labels.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR, help="Processed detection dataset dir.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SEVERITY_DATA_DIR, help="Output severity dataset dir.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="YOLOv8 weights for val/test crops.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SEVERITY_CONFIG, help="Path to severity.yaml.")
    parser.add_argument(
        "--gt-splits",
        nargs="+",
        default=["train"],
        help="Splits to crop from ground truth instead of detector predictions (default: train).",
    )
    parser.add_argument("--device", default=None, help="Inference device for detector predictions.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for crop generation."""
    args = parse_args(argv)
    generate_severity_crops(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        weights_path=args.weights,
        config_path=args.config,
        gt_splits=tuple(args.gt_splits),
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
