"""Unit tests for clean_data, split_data, augment, and download_data helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from ml.src.dataset.augment import (
    augment_training_split,
    compute_class_weights,
    compute_oversample_copies,
)
from ml.src.dataset.clean_data import clean_dataset
from ml.src.dataset.download_data import check_datasets
from ml.src.dataset.split_data import collect_samples, generate_data_yaml, stratified_split_samples


def _write_textured_image(path: Path, seed: int, size: tuple[int, int] = (128, 128)) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def test_clean_dataset_removes_corrupt_and_duplicates(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    # Valid unique images
    _write_textured_image(images_dir / "a.png", seed=1)
    (labels_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    _write_textured_image(images_dir / "b.png", seed=2)
    (labels_dir / "b.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    # Exact duplicate of a.png
    (images_dir / "a_dup.png").write_bytes((images_dir / "a.png").read_bytes())
    (labels_dir / "a_dup.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Corrupt zero-byte image
    (images_dir / "corrupt.jpg").write_bytes(b"")
    (labels_dir / "corrupt.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = clean_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        dhash_threshold=2,
        dry_run=False,
        report_path=tmp_path / "report.json",
    )

    assert report.total_scanned == 4
    assert report.retained == 2
    assert report.removed_corrupt == 1
    assert report.removed_exact_duplicates == 1
    assert not (images_dir / "a_dup.png").exists()
    assert not (labels_dir / "a_dup.txt").exists()
    assert not (images_dir / "corrupt.jpg").exists()
    assert (tmp_path / "report.json").is_file()


def test_split_data_70_20_10_and_yaml(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    for idx in range(20):
        _write_textured_image(images_dir / f"img_{idx:02d}.jpg", seed=idx + 10)
        cls_id = 0 if idx < 10 else 1
        (labels_dir / f"img_{idx:02d}.txt").write_text(f"{cls_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    samples = collect_samples(images_dir, labels_dir)
    splits = stratified_split_samples(samples, train_ratio=0.70, val_ratio=0.20, test_ratio=0.10, seed=42)

    assert len(splits["train"]) == 14
    assert len(splits["val"]) == 4
    assert len(splits["test"]) == 2

    yaml_path = generate_data_yaml(tmp_path / "processed", yaml_path=tmp_path / "data.yaml")
    parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert parsed["nc"] == 6
    assert parsed["names"][0] == "scratch"
    assert parsed["names"][5] == "tire_flat"


def test_augment_and_imbalance_helpers(tmp_path: Path) -> None:
    counts = {0: 100, 1: 10, 2: 0, 3: 50, 4: 20, 5: 5}
    weights = compute_class_weights(counts)
    assert weights[5] > weights[0]
    assert weights[2] == 0.0
    assert compute_oversample_copies([5], counts, base_copies=1, max_copies=4) == 4

    train_img_dir = tmp_path / "train" / "images"
    train_lbl_dir = tmp_path / "train" / "labels"
    train_img_dir.mkdir(parents=True)
    train_lbl_dir.mkdir(parents=True)

    _write_textured_image(train_img_dir / "sample_1.jpg", seed=99, size=(256, 256))
    (train_lbl_dir / "sample_1.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    created = augment_training_split(
        train_images_dir=train_img_dir,
        train_labels_dir=train_lbl_dir,
        base_copies=1,
        max_copies=2,
        balance_classes=False,
        seed=42,
    )
    assert created == 1
    assert (train_img_dir / "sample_1_aug_1.jpg").is_file()
    assert (train_lbl_dir / "sample_1_aug_1.txt").is_file()


def test_check_datasets_runs_without_network() -> None:
    check_datasets("all")
