from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from backend.app.core.config import get_settings
from ml.src.cost.predict import predict_cost
from ml.src.severity.predict import get_severity

PARTS = ("bumper", "hood", "door", "fender", "windshield", "headlight", "taillight", "mirror", "wheel", "roof", "trunk")


def _resolve_detector_weights() -> Path | None:
    settings = get_settings()
    configured = Path(settings["yolo_weights"])
    candidates = [
        configured,
        configured.parent / "yolov8_damage_best.pt",
        configured.parent / "yolov8_damage.onnx",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def infer_image(image_path: Path, conf_threshold: float = 0.25) -> dict[str, Any]:
    try:
        from ml.src.detection.infer import DEFAULT_WEIGHTS_PATH, predict_image

        weights_path = _resolve_detector_weights() or DEFAULT_WEIGHTS_PATH
        if not weights_path.is_file():
            return {
                "detections": [],
                "model_status": "unavailable",
                "warning": "Damage detection model weights are not installed.",
            }
        settings = get_settings()
        return predict_image(
            image_path=image_path,
            weights_path=weights_path,
            conf=conf_threshold,
            device=str(settings["device"]),
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        return {
            "detections": [],
            "model_status": "error",
            "warning": f"Damage detection could not run: {exc}",
        }


def infer_part(detection: dict[str, Any], image_path: Path) -> str:
    bbox = detection.get("bbox")
    if not bbox:
        return "bumper"
    image = cv2.imread(str(image_path))
    if image is None:
        return "bumper"
    height, width = image.shape[:2]
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    damage_type = str(detection.get("damage_type", ""))
    if damage_type == "glass_shatter":
        return "windshield"
    if damage_type == "lamp_broken":
        return "headlight"
    if damage_type == "tire_flat":
        return "wheel"
    if cy < height * 0.35:
        return "hood" if cx < width * 0.62 else "roof"
    if cx < width * 0.25:
        return "fender"
    if cx > width * 0.75:
        return "door"
    return "bumper"


def run_pipeline(
    image_paths: list[Path],
    vehicle_info: dict[str, Any],
    city_tier: str = "tier_1",
    conf_threshold: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    settings = get_settings()
    severity_weights = Path(settings["severity_weights"])
    cost_model_path = Path(settings["cost_model"])

    detections: list[dict[str, Any]] = []
    model_warnings: list[str] = []
    model_status = "ready"
    for image_index, image_path in enumerate(image_paths):
        payload = infer_image(image_path, conf_threshold)
        if payload.get("model_status") in {"unavailable", "error"}:
            model_status = str(payload["model_status"])
            warning = payload.get("warning")
            if warning:
                model_warnings.append(str(warning))
        for detection in payload.get("detections", []):
            item = dict(detection)
            item["image_index"] = image_index
            item["part"] = infer_part(item, image_path)
            try:
                image = cv2.imread(str(image_path))
                bbox = item.get("bbox")
                crop = None
                if image is not None and bbox:
                    x1, y1, x2, y2 = [max(0, int(value)) for value in bbox]
                    crop = image[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
                severity, severity_confidence = get_severity(
                    damage_crop=crop,
                    damage_type=str(item["damage_type"]),
                    area_ratio=float(item["area_ratio"]),
                    confidence=float(item["confidence"]),
                    count=len(payload.get("detections", [])),
                    weights_path=severity_weights,
                )
            except (FileNotFoundError, RuntimeError, ValueError):
                severity, severity_confidence = "moderate", 0.5
            item["severity"] = severity
            item["severity_confidence"] = severity_confidence
            detections.append(item)
    cost = predict_cost(
        vehicle_info=vehicle_info,
        detections=detections,
        city_tier=city_tier,
        model_path=cost_model_path if cost_model_path.is_file() else None,
    )
    cost["pipeline_status"] = model_status
    cost["warnings"] = list(dict.fromkeys(model_warnings))
    if model_status != "ready" and detections:
        cost["pipeline_status"] = "partial"
    return detections, cost
