"""Bbox-safe data augmentation and class-imbalance helpers using Albumentations.

Applies brightness/contrast, blur, rain, rotation, and horizontal flip
transforms ONLY to the training split while keeping bounding boxes valid.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm

from ml.src.dataset.constants import DAMAGE_CLASSES, IMAGE_EXTENSIONS, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_augmentation_pipeline(
    seed: Optional[int] = None,
    min_visibility: float = 0.30,
) -> A.Compose:
    """Create a bounding-box-safe Albumentations pipeline for vehicle damage photos."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=(3, 7), p=1.0),
                ],
                p=0.4,
            ),
            A.RandomRain(p=0.25),
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=min_visibility,
        ),
    )


def parse_yolo_labels(label_path: Path) -> tuple[list[list[float]], list[int]]:
    """Load YOLO bounding boxes and class IDs from a `.txt` label file."""
    bboxes: list[list[float]] = []
    class_labels: list[int] = []
    if not label_path.is_file():
        return bboxes, class_labels

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        # Clamp strictly into (0, 1] for Albumentations YOLO validation safety.
        cx = min(max(cx, 1e-6), 1.0 - 1e-6)
        cy = min(max(cy, 1e-6), 1.0 - 1e-6)
        bw = min(max(bw, 1e-5), 1.0)
        bh = min(max(bh, 1e-5), 1.0)
        bboxes.append([cx, cy, bw, bh])
        class_labels.append(cls_id)
    return bboxes, class_labels


def save_yolo_labels(
    label_path: Path,
    bboxes: list[list[float]] | list[tuple[float, ...]],
    class_labels: list[int],
) -> None:
    """Write YOLO bounding boxes and class labels to disk."""
    lines = [
        f"{int(cls_id)} {float(cx):.6f} {float(cy):.6f} {float(bw):.6f} {float(bh):.6f}"
        for cls_id, (cx, cy, bw, bh) in zip(class_labels, bboxes)
    ]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def compute_class_distribution(labels_dir: Path) -> Counter[int]:
    """Count total bounding boxes per class ID in a YOLO labels directory."""
    counts: Counter[int] = Counter({idx: 0 for idx in range(len(DAMAGE_CLASSES))})
    for label_file in sorted(labels_dir.glob("*.txt")):
        _, class_ids = parse_yolo_labels(label_file)
        counts.update(class_ids)
    return counts


def compute_class_weights(class_counts: dict[int, int]) -> dict[int, float]:
    """Compute smoothed inverse-frequency class weights normalized to mean 1.0."""
    present_counts = [c for c in class_counts.values() if c > 0]
    if not present_counts:
        return {cid: 1.0 for cid in class_counts}

    total_boxes = sum(present_counts)
    num_present = len(present_counts)
    raw_weights = {
        cid: (total_boxes / (num_present * count)) if count > 0 else 0.0
        for cid, count in class_counts.items()
    }
    non_zero = [w for w in raw_weights.values() if w > 0]
    mean_w = sum(non_zero) / len(non_zero) if non_zero else 1.0
    return {cid: round(w / mean_w, 4) for cid, w in raw_weights.items()}


def compute_oversample_copies(
    image_class_ids: list[int],
    class_counts: dict[int, int],
    base_copies: int = 1,
    target_ratio: float = 0.70,
    max_copies: int = 4,
) -> int:
    """Determine how many augmented copies to generate for an image to address class imbalance."""
    if not image_class_ids:
        return 0
    non_zero_counts = [c for c in class_counts.values() if c > 0]
    if not non_zero_counts:
        return base_copies

    max_class_count = max(non_zero_counts)
    rarest_count = min(max(1, class_counts.get(cid, 1)) for cid in set(image_class_ids))
    desired_factor = (max_class_count * target_ratio) / float(rarest_count)
    copies = max(base_copies, int(math.ceil(desired_factor)) - 1)
    return min(copies, max_copies)


def augment_training_split(
    train_images_dir: Path,
    train_labels_dir: Path,
    output_images_dir: Optional[Path] = None,
    output_labels_dir: Optional[Path] = None,
    base_copies: int = 1,
    max_copies: int = 4,
    balance_classes: bool = True,
    seed: int = 42,
) -> int:
    """Generate augmented training images and YOLO labels; returns count created."""
    out_img_dir = output_images_dir or train_images_dir
    out_lbl_dir = output_labels_dir or train_labels_dir
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    pipeline = build_augmentation_pipeline(seed=seed)
    class_counts = compute_class_distribution(train_labels_dir)
    weights = compute_class_weights(class_counts)
    logger.info(
        "Initial train class counts: %s",
        {DAMAGE_CLASSES[k]: v for k, v in sorted(class_counts.items())},
    )
    logger.info(
        "Recommended class weights: %s",
        {DAMAGE_CLASSES[k]: v for k, v in sorted(weights.items())},
    )

    image_paths = sorted(
        path
        for path in train_images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and "_aug_" not in path.stem
    )

    created_count = 0
    for img_path in tqdm(image_paths, desc="Augmenting train", unit="img"):
        lbl_path = train_labels_dir / f"{img_path.stem}.txt"
        bboxes, class_labels = parse_yolo_labels(lbl_path)
        if not bboxes:
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        copies = (
            compute_oversample_copies(
                class_labels,
                class_counts,
                base_copies=base_copies,
                max_copies=max_copies,
            )
            if balance_classes
            else base_copies
        )

        for copy_idx in range(1, copies + 1):
            transformed = pipeline(image=image, bboxes=bboxes, class_labels=class_labels)
            aug_boxes = transformed["bboxes"]
            aug_labels = transformed["class_labels"]
            if not aug_boxes:
                continue

            aug_stem = f"{img_path.stem}_aug_{copy_idx}"
            aug_img_path = out_img_dir / f"{aug_stem}{img_path.suffix.lower()}"
            aug_lbl_path = out_lbl_dir / f"{aug_stem}.txt"

            cv2.imwrite(str(aug_img_path), transformed["image"])
            save_yolo_labels(aug_lbl_path, aug_boxes, aug_labels)
            created_count += 1

    logger.info("Generated %d augmented training images.", created_count)
    return created_count


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for training set augmentation."""
    parser = argparse.ArgumentParser(
        description="Run bbox-safe Albumentations augmentation on the training split."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "train" / "images",
        help="Training images directory.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "train" / "labels",
        help="Training YOLO labels directory.",
    )
    parser.add_argument(
        "--base-copies",
        type=int,
        default=1,
        help="Minimum augmented copies per annotated training image.",
    )
    parser.add_argument(
        "--max-copies",
        type=int,
        default=4,
        help="Maximum augmented copies per image when balancing rare classes.",
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="Disable class-imbalance oversampling and generate --base-copies uniformly.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for training augmentation."""
    args = parse_args(argv)
    augment_training_split(
        train_images_dir=args.images_dir,
        train_labels_dir=args.labels_dir,
        base_copies=args.base_copies,
        max_copies=args.max_copies,
        balance_classes=not args.no_balance,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
