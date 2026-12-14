"""Stratified 70/20/10 train/val/test split and YOLOv8 `data.yaml` generator."""

from __future__ import annotations

import argparse
import logging
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from sklearn.model_selection import train_test_split

from ml.src.dataset.constants import (
    DAMAGE_CLASSES,
    DATA_YAML_PATH,
    IMAGE_EXTENSIONS,
    PROCESSED_DATA_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageSample:
    """Paired image path, optional label path, and class IDs found in its boxes."""

    image_path: Path
    label_path: Optional[Path]
    class_ids: tuple[int, ...]


def read_yolo_class_ids(label_path: Optional[Path]) -> tuple[int, ...]:
    """Read class IDs from a YOLO `.txt` label file."""
    if label_path is None or not label_path.is_file():
        return ()
    class_ids: list[int] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            try:
                class_ids.append(int(parts[0]))
            except ValueError:
                continue
    return tuple(class_ids)


def collect_samples(images_dir: Path, labels_dir: Path) -> list[ImageSample]:
    """Collect all images and paired YOLO label files from source directories."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    samples: list[ImageSample] = []
    for img_path in image_paths:
        lbl_candidate = labels_dir / f"{img_path.stem}.txt"
        lbl_path = lbl_candidate if lbl_candidate.is_file() else None
        samples.append(
            ImageSample(
                image_path=img_path,
                label_path=lbl_path,
                class_ids=read_yolo_class_ids(lbl_path),
            )
        )
    return samples


def compute_stratification_labels(samples: list[ImageSample]) -> list[int]:
    """Assign each image a stratification label using its rarest damage class."""
    global_counts: Counter[int] = Counter()
    for sample in samples:
        global_counts.update(sample.class_ids)

    raw_labels: list[int] = []
    for sample in samples:
        if not sample.class_ids:
            raw_labels.append(-1)
        else:
            rarest_cls = min(
                set(sample.class_ids),
                key=lambda cid: (global_counts[cid], cid),
            )
            raw_labels.append(rarest_cls)

    stratum_counts = Counter(raw_labels)
    # Collapse singleton/tiny strata (< 3 items) so sklearn stratified splits do not fail.
    return [lbl if stratum_counts[lbl] >= 3 else -2 for lbl in raw_labels]


def _safe_stratified_split(
    indices: list[int],
    strat_labels: list[int],
    test_count: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Run stratified split when valid, falling back to unstratified split for tiny datasets."""
    if len(indices) < 2 or test_count <= 0:
        return indices, []

    subset_labels = [strat_labels[i] for i in indices]
    counts = Counter(subset_labels)
    can_stratify = (
        len(counts) > 1
        and min(counts.values()) >= 2
        and test_count >= len(counts)
        and (len(indices) - test_count) >= len(counts)
    )
    return train_test_split(
        indices,
        test_size=test_count,
        random_state=seed,
        stratify=subset_labels if can_stratify else None,
    )


def stratified_split_samples(
    samples: list[ImageSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[ImageSample]]:
    """Split samples into `train`, `val`, and `test` sets with a fixed random seed."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {total})."
        )
    if len(samples) < 3:
        raise ValueError(f"Need at least 3 samples to create train/val/test splits (got {len(samples)}).")

    strat_labels = compute_stratification_labels(samples)
    all_indices = list(range(len(samples)))

    # Compute exact integer counts to avoid IEEE-754 rounding drift in sklearn test_size.
    n_total = len(samples)
    n_val = max(1, round(n_total * val_ratio))
    n_test = max(1, round(n_total * test_ratio))
    n_temp = min(n_total - 1, n_val + n_test)
    n_test = min(n_temp - 1, n_test)

    train_idx, temp_idx = _safe_stratified_split(
        all_indices, strat_labels, test_count=n_temp, seed=seed
    )
    val_idx, test_idx = _safe_stratified_split(
        temp_idx, strat_labels, test_count=n_test, seed=seed
    )

    return {
        "train": [samples[i] for i in train_idx],
        "val": [samples[i] for i in val_idx],
        "test": [samples[i] for i in test_idx],
    }


def write_split_files(
    splits: dict[str, list[ImageSample]],
    output_dir: Path,
    move_files: bool = False,
) -> None:
    """Copy or move split image/label pairs into `output_dir/{train,val,test}/{images,labels}`."""
    transfer_fn = shutil.move if move_files else shutil.copy2

    for split_name, items in splits.items():
        img_out = output_dir / split_name / "images"
        lbl_out = output_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for sample in items:
            dest_img = img_out / sample.image_path.name
            if sample.image_path.resolve() != dest_img.resolve():
                transfer_fn(str(sample.image_path), str(dest_img))

            dest_lbl = lbl_out / f"{sample.image_path.stem}.txt"
            if sample.label_path is not None and sample.label_path.is_file():
                if sample.label_path.resolve() != dest_lbl.resolve():
                    transfer_fn(str(sample.label_path), str(dest_lbl))
            else:
                dest_lbl.write_text("", encoding="utf-8")


def generate_data_yaml(
    processed_dir: Path,
    yaml_path: Path = DATA_YAML_PATH,
    classes: tuple[str, ...] = DAMAGE_CLASSES,
) -> Path:
    """Write a YOLOv8 `data.yaml` configuration file."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": processed_dir.resolve().as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    logger.info("Generated %s", yaml_path)
    return yaml_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset splitting."""
    parser = argparse.ArgumentParser(
        description="Stratified 70/20/10 train/val/test split and data.yaml generation."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified" / "images",
        help="Source images directory.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified" / "labels",
        help="Source YOLO labels directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Output directory for train/val/test subdirectories.",
    )
    parser.add_argument(
        "--yaml-path",
        type=Path,
        default=DATA_YAML_PATH,
        help="Output path for YOLOv8 data.yaml.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed.")
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move files instead of copying them into split directories.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for dataset splitting."""
    args = parse_args(argv)
    samples = collect_samples(args.images_dir, args.labels_dir)
    splits = stratified_split_samples(
        samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    write_split_files(splits, args.output_dir, move_files=args.move)
    generate_data_yaml(args.output_dir, yaml_path=args.yaml_path)

    for name, items in splits.items():
        cls_counter: Counter[str] = Counter()
        for item in items:
            for cid in item.class_ids:
                if 0 <= cid < len(DAMAGE_CLASSES):
                    cls_counter[DAMAGE_CLASSES[cid]] += 1
        logger.info("Split %-5s | images=%d | boxes=%s", name, len(items), dict(cls_counter))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
