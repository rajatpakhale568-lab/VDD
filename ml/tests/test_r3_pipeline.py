"""Tests for the Phase R3 GPU orchestration helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.src.r3_pipeline import (
    update_env_model_paths,
    verify_detection_metrics,
    verify_severity_metrics,
)


def test_verify_detection_metrics_gate(tmp_path: Path) -> None:
    metrics_path = tmp_path / "detection_metrics.json"
    metrics_path.write_text(json.dumps({"mAP@50": 0.71}), encoding="utf-8")
    assert verify_detection_metrics(metrics_path, 0.70) == pytest.approx(0.71)

    metrics_path.write_text(json.dumps({"mAP@50": 0.69}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="below target"):
        verify_detection_metrics(metrics_path, 0.70)


def test_verify_severity_metrics_gate(tmp_path: Path) -> None:
    metrics_path = tmp_path / "severity_metrics.json"
    metrics_path.write_text(json.dumps({"weighted_f1": 0.81}), encoding="utf-8")
    assert verify_severity_metrics(metrics_path, 0.80) == pytest.approx(0.81)

    metrics_path.write_text(json.dumps({"weighted_f1": 0.79}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="below target"):
        verify_severity_metrics(metrics_path, 0.80)


def test_update_env_model_paths(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "YOLO_MODEL_PATH=old.pt\n"
        "SEVERITY_MODEL_PATH=old_severity.pt\n"
        "INFERENCE_DEVICE=cpu\n",
        encoding="utf-8",
    )
    update_env_model_paths(env_path)
    content = env_path.read_text(encoding="utf-8")
    assert "YOLO_MODEL_PATH=ml/models/yolov8_damage.onnx" in content
    assert "SEVERITY_MODEL_PATH=ml/models/severity_best.pt" in content
