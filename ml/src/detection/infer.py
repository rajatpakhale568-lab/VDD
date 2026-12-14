"""Run YOLOv8 damage detection inference and return PLAN.md JSON output."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional

import cv2
from ultralytics import YOLO

from ml.src.dataset.constants import DAMAGE_CLASSES, ML_ROOT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS_PATH: Path = ML_ROOT / "models" / "yolov8_damage_best.pt"


def load_detector(weights_path: Path, device: Optional[str] = None) -> YOLO:
    """Load a trained YOLOv8 model (`.pt` or `.onnx`) for detection."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    model = YOLO(str(weights_path), task="detect")
    if device and weights_path.suffix.lower() == ".pt":
        model.to(device)
    return model


def format_ultralytics_result(
    result: Any,
    class_names: dict[int, str],
    img_width: int,
    img_height: int,
) -> dict[str, Any]:
    """Format an Ultralytics `Results` object into the PLAN.md Section 7.1 JSON schema."""
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return {"detections": detections}

    img_area = float(max(1, img_width * img_height))
    xyxy_list = boxes.xyxy.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()

    masks = getattr(result, "masks", None)
    mask_data = masks.data.cpu().numpy() if (masks is not None and getattr(masks, "data", None) is not None) else None

    for idx, (raw_box, raw_conf, raw_cls) in enumerate(zip(xyxy_list, conf_list, cls_list)):
        x1 = max(0.0, min(float(raw_box[0]), float(img_width)))
        y1 = max(0.0, min(float(raw_box[1]), float(img_height)))
        x2 = max(0.0, min(float(raw_box[2]), float(img_width)))
        y2 = max(0.0, min(float(raw_box[3]), float(img_height)))

        if mask_data is not None and idx < len(mask_data):
            m = mask_data[idx]
            area_ratio = float((m > 0.5).sum()) / float(max(1, m.size))
        else:
            box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_ratio = box_area / img_area

        cls_id = int(raw_cls)
        damage_type = class_names.get(cls_id, f"class_{cls_id}")

        detections.append(
            {
                "damage_type": damage_type,
                "part": None,
                "confidence": round(float(raw_conf), 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "area_ratio": round(min(max(area_ratio, 0.0), 1.0), 6),
            }
        )

    return {"detections": detections}


def predict_image(
    image_path: Path,
    model: Optional[YOLO] = None,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Run damage detection on a single image file and return PLAN.md JSON payload."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to read image (corrupt or unsupported): {image_path}")
    img_height, img_width = img.shape[:2]

    detector = model or load_detector(weights_path, device=device)
    predict_kwargs: dict[str, Any] = {
        "source": str(image_path),
        "conf": float(conf),
        "iou": float(iou),
        "imgsz": int(imgsz),
        "verbose": False,
    }
    if device:
        predict_kwargs["device"] = device

    results = detector.predict(**predict_kwargs)
    if not results:
        return {"detections": []}

    raw_names = getattr(detector, "names", None) or {i: n for i, n in enumerate(DAMAGE_CLASSES)}
    class_names = {int(k): str(v) for k, v in raw_names.items()}
    return format_ultralytics_result(results[0], class_names, img_width=img_width, img_height=img_height)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for single-image inference."""
    parser = argparse.ArgumentParser(description="Run YOLOv8 damage detection on an image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input vehicle image.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Path to .pt or .onnx weights.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Inference device (e.g. 0, cpu).")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save output JSON.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for single-image inference."""
    args = parse_args(argv)
    payload = predict_image(
        image_path=args.image,
        weights_path=args.weights,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )
    formatted = json.dumps(payload, indent=2)
    print(formatted)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formatted + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
