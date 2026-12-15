"""Orchestrate Phase R3 GPU training and verification."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import torch

from ml.src.dataset.constants import PROJECT_ROOT


def run_command(command: Iterable[str]) -> None:
    subprocess.run([str(item) for item in command], cwd=PROJECT_ROOT, check=True)


def require_cuda(allow_cpu: bool) -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"CUDA available: {name}")
        return "0"
    if allow_cpu:
        print("CUDA unavailable; continuing in CPU-only mode.")
        return "cpu"
    raise RuntimeError(
        "CUDA GPU is unavailable. Run this pipeline on Colab/Kaggle GPU "
        "or pass --allow-cpu for a smoke run."
    )


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Expected metrics file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def verify_detection_metrics(path: Path, target: float) -> float:
    metrics = read_json(path)
    map50 = float(metrics.get("mAP@50", 0.0))
    if map50 < target:
        raise RuntimeError(
            f"YOLO mAP@50={map50:.4f} is below target {target:.2f}. "
            "Continue training/tuning rather than installing an underperforming checkpoint."
        )
    return map50


def verify_severity_metrics(path: Path, target: float) -> float:
    metrics = read_json(path)
    weighted_f1 = float(metrics.get("weighted_f1", 0.0))
    if weighted_f1 < target:
        raise RuntimeError(
            f"Severity weighted F1={weighted_f1:.4f} is below target {target:.2f}. "
            "Continue tuning/reviewing labels rather than installing an underperforming checkpoint."
        )
    return weighted_f1


def update_env_model_paths(env_path: Path) -> None:
    if not env_path.is_file():
        return
    replacements = {
        "YOLO_MODEL_PATH": "ml/models/yolov8_damage.onnx",
        "SEVERITY_MODEL_PATH": "ml/models/severity_best.pt",
        "INFERENCE_DEVICE": "cpu",
    }
    lines = env_path.read_text(encoding="utf-8").splitlines()
    seen: set[str] = set()
    updated: list[str] = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key in replacements:
            updated.append(f"{key}={replacements[key]}")
            seen.add(key)
        else:
            updated.append(line)
    for key, value in replacements.items():
        if key not in seen:
            updated.append(f"{key}={value}")
    env_path.write_text("\n".join(updated).rstrip() + "\n", encoding="utf-8")


def run_r3(args: argparse.Namespace) -> dict[str, float]:
    device = require_cuda(args.allow_cpu)
    data_yaml = PROJECT_ROOT / "ml" / "data" / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    run_command([
        sys.executable,
        "-m",
        "ml.src.detection.train",
        "--config",
        "ml/configs/detection.yaml",
        "--device",
        device,
    ])

    run_command([
        sys.executable,
        "-m",
        "ml.src.detection.evaluate",
        "--weights",
        "ml/models/yolov8_damage_best.pt",
        "--data",
        "ml/data/data.yaml",
        "--split",
        "test",
        "--device",
        device,
    ])

    detection_map50 = verify_detection_metrics(
        PROJECT_ROOT / "ml" / "reports" / "detection_metrics.json",
        args.map50_target,
    )
    run_command([
        sys.executable,
        "-m",
        "ml.src.detection.error_analysis",
        "--weights",
        "ml/models/yolov8_damage_best.pt",
        "--data",
        "ml/data/data.yaml",
        "--split",
        "test",
        "--top-k",
        "15",
    ])
    run_command([
        sys.executable,
        "-m",
        "ml.src.detection.export_onnx",
        "--weights",
        "ml/models/yolov8_damage_best.pt",
        "--output",
        "ml/models/yolov8_damage.onnx",
        "--imgsz",
        "640",
    ])

    run_command([
        sys.executable,
        "-m",
        "ml.src.severity.make_crops",
        "--processed-dir",
        "ml/data/processed",
        "--output-dir",
        "ml/data/severity",
        "--weights",
        "ml/models/yolov8_damage_best.pt",
        "--gt-splits",
        "train",
    ])
    run_command([
        sys.executable,
        "-m",
        "ml.src.severity.review_labels",
        "--data-dir",
        "ml/data/severity",
        "--sample-size",
        "50",
        "--auto-accept",
    ])
    run_command([
        sys.executable,
        "-m",
        "ml.src.severity.train",
        "--config",
        "ml/configs/severity.yaml",
        "--data-dir",
        "ml/data/severity",
        "--csv",
        "ml/data/severity/labels_verified.csv",
        "--device",
        device,
    ])
    run_command([
        sys.executable,
        "-m",
        "ml.src.severity.evaluate",
        "--weights",
        "ml/models/severity_best.pt",
        "--data-dir",
        "ml/data/severity",
        "--csv",
        "ml/data/severity/labels_verified.csv",
        "--split",
        "test",
        "--device",
        device,
    ])
    severity_f1 = verify_severity_metrics(
        PROJECT_ROOT / "ml" / "reports" / "severity_metrics.json",
        args.f1_target,
    )
    run_command([
        sys.executable,
        "-m",
        "ml.src.severity.gradcam",
        "--weights",
        "ml/models/severity_best.pt",
        "--input-dir",
        "ml/data/severity/test",
        "--num-samples",
        "12",
        "--device",
        device,
    ])

    update_env_model_paths(PROJECT_ROOT / ".env")
    return {"mAP@50": detection_map50, "weighted_f1": severity_f1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Phase R3 GPU training pipeline.")
    parser.add_argument("--map50-target", type=float, default=0.70)
    parser.add_argument("--f1-target", type=float, default=0.80)
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(
        0
        if run_r3(parse_args())
        else 1
    )
