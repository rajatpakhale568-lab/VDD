"""Export trained YOLOv8 `.pt` weights to ONNX and verify output parity."""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO

from ml.src.dataset.constants import ML_ROOT
from ml.src.detection.infer import DEFAULT_WEIGHTS_PATH, predict_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_ONNX_PATH: Path = ML_ROOT / "models" / "yolov8_damage.onnx"


def verify_onnx_parity(
    pt_weights: Path,
    onnx_weights: Path,
    sample_image: Optional[Path] = None,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    bbox_atol: float = 2.0,
    conf_atol: float = 0.02,
) -> dict[str, Any]:
    """Verify ONNX graph validity and compare ONNX vs PyTorch predictions on a sample image."""
    onnx_model = onnx.load(str(onnx_weights))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_weights), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    dummy_input = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    ort_outputs = session.run(None, {input_meta.name: dummy_input})
    if not ort_outputs or not np.all(np.isfinite(ort_outputs[0])):
        raise AssertionError("ONNX Runtime returned empty or non-finite output tensor.")

    temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if sample_image is None:
            temp_dir = tempfile.TemporaryDirectory()
            sample_image = Path(temp_dir.name) / "parity_sample.jpg"
            rng = np.random.default_rng(42)
            synthetic = rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)
            cv2.imwrite(str(sample_image), synthetic)

        pt_pred = predict_image(
            sample_image,
            weights_path=pt_weights,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device="cpu",
        )
        onnx_pred = predict_image(
            sample_image,
            weights_path=onnx_weights,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device="cpu",
        )
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    pt_dets = pt_pred["detections"]
    onnx_dets = onnx_pred["detections"]
    if len(pt_dets) != len(onnx_dets):
        raise AssertionError(
            f"Detection count mismatch: PyTorch={len(pt_dets)} vs ONNX={len(onnx_dets)}"
        )

    max_bbox_diff = 0.0
    max_conf_diff = 0.0
    for d_pt, d_onnx in zip(pt_dets, onnx_dets):
        if d_pt["damage_type"] != d_onnx["damage_type"]:
            raise AssertionError(
                f"Class mismatch: PyTorch={d_pt['damage_type']} vs ONNX={d_onnx['damage_type']}"
            )
        bbox_diff = max(abs(a - b) for a, b in zip(d_pt["bbox"], d_onnx["bbox"]))
        conf_diff = abs(d_pt["confidence"] - d_onnx["confidence"])
        max_bbox_diff = max(max_bbox_diff, bbox_diff)
        max_conf_diff = max(max_conf_diff, conf_diff)

    if max_bbox_diff > bbox_atol or max_conf_diff > conf_atol:
        raise AssertionError(
            f"ONNX parity exceeded tolerance: max_bbox_diff={max_bbox_diff:.4f} (tol={bbox_atol}), "
            f"max_conf_diff={max_conf_diff:.4f} (tol={conf_atol})"
        )

    report = {
        "pt_weights": str(pt_weights),
        "onnx_weights": str(onnx_weights),
        "onnx_output_shape": list(ort_outputs[0].shape),
        "detections_compared": len(pt_dets),
        "max_bbox_diff": round(max_bbox_diff, 4),
        "max_conf_diff": round(max_conf_diff, 6),
        "parity_ok": True,
    }
    logger.info("ONNX parity verified: %s", report)
    return report


def export_to_onnx(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    output_path: Path = DEFAULT_ONNX_PATH,
    imgsz: int = 640,
    opset: int = 12,
    simplify: bool = False,
    dynamic: bool = False,
    sample_image: Optional[Path] = None,
    verify: bool = True,
) -> tuple[Path, Optional[dict[str, Any]]]:
    """Export YOLOv8 `.pt` weights to ONNX and optionally verify PyTorch parity."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"PyTorch weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            dynamic=dynamic,
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output_path.resolve():
        shutil.move(str(exported), str(output_path))
    logger.info("Exported ONNX model to %s", output_path)

    verification = (
        verify_onnx_parity(
            pt_weights=weights_path,
            onnx_weights=output_path,
            sample_image=sample_image,
            imgsz=imgsz,
        )
        if verify
        else None
    )
    return output_path, verification


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for ONNX export."""
    parser = argparse.ArgumentParser(description="Export YOLOv8 .pt model to ONNX and verify output.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Input .pt weights path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_ONNX_PATH, help="Output .onnx file path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export input image size.")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version.")
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim graph simplification.")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic ONNX batch/axes.")
    parser.add_argument("--image", type=Path, default=None, help="Optional sample image for parity check.")
    parser.add_argument("--no-verify", action="store_true", help="Skip PyTorch vs ONNX parity check.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for ONNX export."""
    args = parse_args(argv)
    export_to_onnx(
        weights_path=args.weights,
        output_path=args.output,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
        dynamic=args.dynamic,
        sample_image=args.image,
        verify=not args.no_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
