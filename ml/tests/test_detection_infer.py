"""Pytest suite for Phase 2 YOLOv8 detection modules (infer, train, evaluate, error_analysis, export_onnx)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from ml.src.detection.error_analysis import BoxItem, compute_iou_xyxy, match_predictions_to_gt
from ml.src.detection.evaluate import (
    compute_f1,
    extract_metrics_payload,
    save_confusion_matrix_plot,
    save_per_class_ap_plot,
)
from ml.src.detection.infer import format_ultralytics_result, predict_image
from ml.src.detection.train import (
    DEFAULT_CONFIG_PATH,
    apply_cli_overrides,
    load_training_config,
    parse_args as parse_train_args,
)


class _DummyBoxes:
    def __init__(self, xyxy: list[list[float]], conf: list[float], cls: list[int]) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


class _DummyDetector:
    names = {0: "scratch", 1: "dent", 2: "crack", 3: "glass_shatter", 4: "lamp_broken", 5: "tire_flat"}

    def __init__(self, boxes: _DummyBoxes) -> None:
        self._boxes = boxes

    def predict(self, **kwargs):  # type: ignore[no-untyped-def]
        return [SimpleNamespace(boxes=self._boxes, masks=None)]


def test_infer_returns_valid_json_keys_on_sample_image(tmp_path: Path) -> None:
    sample_img = tmp_path / "damaged_car.jpg"
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    cv2.imwrite(str(sample_img), img)

    dummy_model = _DummyDetector(_DummyBoxes([[40.0, 20.0, 140.0, 120.0]], [0.91], [1]))
    payload = predict_image(
        image_path=sample_img,
        model=dummy_model,  # type: ignore[arg-type]
        conf=0.25,
        iou=0.45,
    )

    serialized = json.dumps(payload)
    parsed = json.loads(serialized)

    assert "detections" in parsed
    assert isinstance(parsed["detections"], list)
    assert len(parsed["detections"]) == 1

    det = parsed["detections"][0]
    assert set(det.keys()) == {"damage_type", "part", "confidence", "bbox", "area_ratio"}
    assert det["damage_type"] == "dent"
    assert det["confidence"] == pytest.approx(0.91, abs=1e-4)
    assert det["bbox"] == [40.0, 20.0, 140.0, 120.0]
    # (100 * 100) / (400 * 200) = 10000 / 80000 = 0.125
    assert det["area_ratio"] == pytest.approx(0.125, abs=1e-6)


def test_format_ultralytics_result_handles_empty_boxes() -> None:
    empty_res = SimpleNamespace(boxes=_DummyBoxes([], [], []), masks=None)
    assert format_ultralytics_result(empty_res, {0: "scratch"}, 640, 480) == {"detections": []}


def test_detection_config_and_cli_overrides() -> None:
    cfg = load_training_config(DEFAULT_CONFIG_PATH)
    assert cfg["model"] == "yolov8s.pt"
    assert cfg["imgsz"] == 640
    assert cfg["cos_lr"] is True
    assert cfg["patience"] == 20

    args = parse_train_args(["--model", "yolov8m.pt", "--epochs", "50", "--no-cos-lr"])
    merged = apply_cli_overrides(cfg, args)
    assert merged["model"] == "yolov8m.pt"
    assert merged["epochs"] == 50
    assert merged["cos_lr"] is False


def test_evaluate_metrics_extraction_and_plots(tmp_path: Path) -> None:
    assert compute_f1(0.8, 0.8) == pytest.approx(0.8)
    assert compute_f1(0.0, 0.0) == 0.0

    mock_box = SimpleNamespace(
        map50=0.76,
        map=0.52,
        mp=0.80,
        mr=0.72,
        ap50=[0.81, 0.71],
        ap=[0.55, 0.49],
        p=[0.84, 0.76],
        r=[0.75, 0.69],
        ap_class_index=[0, 1],
    )
    mock_cm = SimpleNamespace(matrix=np.array([[10, 1, 0], [2, 8, 1], [0, 1, 0]]))
    mock_val = SimpleNamespace(box=mock_box, confusion_matrix=mock_cm)

    payload = extract_metrics_payload(mock_val, {0: "scratch", 1: "dent"})
    assert payload["mAP@50"] == pytest.approx(0.76)
    assert payload["per_class"]["scratch"]["ap50"] == pytest.approx(0.81)

    cm_plot = tmp_path / "cm.png"
    ap_plot = tmp_path / "ap.png"
    save_confusion_matrix_plot(payload["confusion_matrix"], payload["class_names"], cm_plot)
    save_per_class_ap_plot(payload["per_class"], ap_plot)
    assert cm_plot.is_file()
    assert ap_plot.is_file()


def test_error_analysis_iou_and_matching() -> None:
    assert compute_iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)

    gts = [
        BoxItem(class_id=0, xyxy=(10, 10, 50, 50)),
        BoxItem(class_id=1, xyxy=(100, 100, 150, 150)),
    ]
    preds = [
        BoxItem(class_id=0, xyxy=(12, 12, 48, 48), confidence=0.90),  # TP
        BoxItem(class_id=2, xyxy=(200, 200, 240, 240), confidence=0.75),  # FP
    ]
    tps, fps, fns = match_predictions_to_gt(preds, gts, iou_threshold=0.50)
    assert len(tps) == 1
    assert len(fps) == 1
    assert len(fns) == 1
    assert fns[0].class_id == 1
