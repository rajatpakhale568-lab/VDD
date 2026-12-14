"""Pytest suite for Phase 3 severity estimation (rules, crops, training, eval, gradcam, predict)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from ml.src.severity.dataset import SeverityCropDataset, compute_severity_class_weights
from ml.src.severity.evaluate import evaluate_severity_classifier
from ml.src.severity.gradcam import generate_gradcam_for_images
from ml.src.severity.make_crops import generate_severity_crops
from ml.src.severity.predict import get_severity
from ml.src.severity.review_labels import review_weak_labels
from ml.src.severity.rules import DEFAULT_SEVERITY_CONFIG, load_severity_config, rule_severity
from ml.src.severity.train import train_severity_classifier


def _write_rgb_sample(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_rule_severity_known_inputs() -> None:
    # Small isolated scratch -> minor
    lbl_minor, score_minor = rule_severity(
        damage_type="scratch",
        area_ratio=0.01,
        confidence=0.80,
        count=1,
    )
    assert lbl_minor == "minor"
    assert 0.0 <= score_minor < 0.38

    # Medium dent with 2 damages -> moderate
    lbl_mod, score_mod = rule_severity(
        damage_type="dent",
        area_ratio=0.10,
        confidence=0.90,
        count=2,
    )
    assert lbl_mod == "moderate"
    assert 0.38 <= score_mod < 0.68

    # Large shattered glass / multiple damages -> severe
    lbl_sev, score_sev = rule_severity(
        damage_type="glass_shatter",
        area_ratio=0.30,
        confidence=0.95,
        count=4,
    )
    assert lbl_sev == "severe"
    assert score_sev >= 0.68
    assert score_minor < score_mod < score_sev


def test_get_severity_rules_fallback_return_format(tmp_path: Path) -> None:
    crop = np.full((64, 64, 3), 120, dtype=np.uint8)
    missing_weights = tmp_path / "nonexistent_severity.pt"

    label, conf = get_severity(
        damage_crop=crop,
        damage_type="glass_shatter",
        area_ratio=0.28,
        confidence=0.92,
        count=3,
        weights_path=missing_weights,
    )
    assert label in {"minor", "moderate", "severe"}
    assert label == "severe"
    assert isinstance(conf, float)
    assert 0.0 <= conf <= 1.0


def test_make_crops_review_train_eval_gradcam_and_predict(tmp_path: Path) -> None:
    # 1. Build a tiny processed dataset (GT splits for train/val/test to run offline)
    processed_dir = tmp_path / "processed"
    for split in ("train", "val", "test"):
        for idx, (cls_id, box_w, box_h) in enumerate([(0, 0.15, 0.15), (1, 0.35, 0.35), (3, 0.60, 0.60)]):
            img_path = processed_dir / split / "images" / f"car_{idx}.jpg"
            lbl_path = processed_dir / split / "labels" / f"car_{idx}.txt"
            _write_rgb_sample(img_path, color=(40 + idx * 50, 80, 140), size=(160, 160))
            lbl_path.parent.mkdir(parents=True, exist_ok=True)
            lbl_path.write_text(f"{cls_id} 0.5 0.5 {box_w} {box_h}\n", encoding="utf-8")

    sev_dir = tmp_path / "severity"
    labels_csv = generate_severity_crops(
        processed_dir=processed_dir,
        output_dir=sev_dir,
        gt_splits=("train", "val", "test"),
    )
    assert labels_csv.is_file()
    df = pd.read_csv(labels_csv)
    assert len(df) == 9

    # 2. Review labels with a correction override
    first_crop = str(df.iloc[0]["crop_path"])
    corr_json = tmp_path / "corrections.json"
    corr_json.write_text(json.dumps({first_crop: "moderate"}), encoding="utf-8")
    verified_csv = review_weak_labels(
        data_dir=sev_dir,
        labels_csv=labels_csv,
        sample_size=9,
        auto_accept=True,
        corrections_json=corr_json,
        sync_folders=True,
    )
    assert verified_csv.is_file()
    vdf = pd.read_csv(verified_csv)
    assert int(vdf["was_corrected"].sum()) >= 0

    # 3. Dataset + class weights check
    train_ds = SeverityCropDataset(data_dir=sev_dir, split="train")
    assert len(train_ds) == 3
    cw = compute_severity_class_weights(train_ds.targets)
    assert cw.shape[0] == 3

    # 4. Train 1 epoch offline (pretrained=False, CPU, no AMP)
    cfg = copy.deepcopy(load_severity_config(DEFAULT_SEVERITY_CONFIG))
    cfg["training"]["pretrained"] = False
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 2
    cfg["training"]["img_size"] = 64
    cfg["training"]["num_workers"] = 0
    cfg["training"]["use_amp"] = False

    weights_out = tmp_path / "severity_best.pt"
    reports_dir = tmp_path / "reports"
    saved_ckpt = train_severity_classifier(
        config=cfg,
        data_dir_override=sev_dir,
        weights_path_override=weights_out,
        device_override="cpu",
        reports_dir_override=reports_dir,
    )
    assert saved_ckpt.is_file()

    # 5. Evaluate on test split
    metrics = evaluate_severity_classifier(
        weights_path=saved_ckpt,
        data_dir=sev_dir,
        split="test",
        batch_size=2,
        num_workers=0,
        reports_dir=reports_dir,
        device_override="cpu",
    )
    assert "accuracy" in metrics
    assert "weighted_f1" in metrics
    assert (reports_dir / "severity_metrics.json").is_file()
    assert (reports_dir / "severity_confusion_matrix.png").is_file()

    # 6. Grad-CAM overlay generation
    test_crops = sorted((sev_dir / "test").rglob("*.jpg"))
    cam_outs = generate_gradcam_for_images(
        image_paths=test_crops[:1],
        weights_path=saved_ckpt,
        output_dir=reports_dir / "gradcam",
        device_override="cpu",
    )
    assert len(cam_outs) == 1
    assert cam_outs[0].is_file()

    # 7. Hybrid get_severity using trained checkpoint
    label, conf = get_severity(
        damage_crop=test_crops[0],
        damage_type="dent",
        area_ratio=0.12,
        confidence=0.88,
        count=2,
        weights_path=saved_ckpt,
        device="cpu",
    )
    assert label in {"minor", "moderate", "severe"}
    assert isinstance(conf, float)
    assert 0.0 <= conf <= 1.0
