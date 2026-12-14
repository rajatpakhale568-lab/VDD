"""Collect and visualize worst false-positive and false-negative predictions."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import yaml
from tqdm import tqdm

from ml.src.dataset.constants import DAMAGE_CLASSES, DATA_YAML_PATH, IMAGE_EXTENSIONS, ML_ROOT
from ml.src.detection.infer import DEFAULT_WEIGHTS_PATH, load_detector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_FAILURES_DIR: Path = ML_ROOT / "reports" / "failures"


@dataclass(frozen=True)
class BoxItem:
    """Detected or ground-truth bounding box in pixel XYXY coordinates."""

    class_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float = 1.0


def compute_iou_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two `(x1, y1, x2, y2)` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def match_predictions_to_gt(
    predictions: list[BoxItem],
    ground_truths: list[BoxItem],
    iou_threshold: float = 0.50,
) -> tuple[list[BoxItem], list[BoxItem], list[BoxItem]]:
    """Match predicted boxes to ground truths; returns `(true_positives, false_positives, false_negatives)`."""
    sorted_preds = sorted(predictions, key=lambda p: p.confidence, reverse=True)
    matched_gt_indices: set[int] = set()
    tps: list[BoxItem] = []
    fps: list[BoxItem] = []

    for pred in sorted_preds:
        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt in enumerate(ground_truths):
            if gt_idx in matched_gt_indices or gt.class_id != pred.class_id:
                continue
            iou = compute_iou_xyxy(pred.xyxy, gt.xyxy)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            matched_gt_indices.add(best_gt_idx)
            tps.append(pred)
        else:
            fps.append(pred)

    fns = [gt for idx, gt in enumerate(ground_truths) if idx not in matched_gt_indices]
    return tps, fps, fns


def load_yolo_gt_boxes(label_path: Path, img_width: int, img_height: int) -> list[BoxItem]:
    """Read normalized YOLO ground-truth labels and convert to pixel XYXY `BoxItem` objects."""
    if not label_path.is_file():
        return []
    items: list[BoxItem] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = max(0.0, (cx - bw / 2.0) * img_width)
        y1 = max(0.0, (cy - bh / 2.0) * img_height)
        x2 = min(float(img_width), (cx + bw / 2.0) * img_width)
        y2 = min(float(img_height), (cy + bh / 2.0) * img_height)
        items.append(BoxItem(class_id=cid, xyxy=(x1, y1, x2, y2), confidence=1.0))
    return items


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    """Resolve `(images_dir, labels_dir)` from `data.yaml` for a given split."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root_path = Path(cfg["path"])
    if not root_path.is_absolute():
        root_path = (data_yaml.parent / root_path).resolve()

    split_rel = Path(cfg[split])
    images_dir = split_rel if split_rel.is_absolute() else (root_path / split_rel)
    labels_dir = images_dir.parent / "labels"
    return images_dir, labels_dir


def _draw_annotated_failure(
    img_bgr: Any,
    tps: list[BoxItem],
    fps: list[BoxItem],
    fns: list[BoxItem],
    class_names: dict[int, str],
) -> Any:
    """Draw TP (blue), FP (red), and missed GT/FN (green) boxes onto a BGR image copy."""
    canvas = img_bgr.copy()

    def draw_box(box: BoxItem, color: tuple[int, int, int], prefix: str, show_conf: bool) -> None:
        x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy)
        cls_name = class_names.get(box.class_id, f"cls_{box.class_id}")
        text = f"{prefix}:{cls_name} {box.confidence:.2f}" if show_conf else f"{prefix}:{cls_name}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            text,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    for item in fns:
        draw_box(item, (34, 197, 94), "FN(GT)", show_conf=False)
    for item in tps:
        draw_box(item, (246, 130, 59), "TP", show_conf=True)
    for item in fps:
        draw_box(item, (68, 68, 239), "FP", show_conf=True)

    return canvas


def run_error_analysis(
    weights_path: Path,
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path = DEFAULT_FAILURES_DIR,
    conf: float = 0.25,
    iou: float = 0.45,
    match_iou: float = 0.50,
    imgsz: int = 640,
    top_k: int = 15,
    device: Optional[str] = None,
) -> dict[str, Any]:
    """Analyze predictions vs ground truth and save worst FP/FN images."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_detector(weights_path, device=device)
    raw_names = getattr(model, "names", None) or {i: n for i, n in enumerate(DAMAGE_CLASSES)}
    class_names = {int(k): str(v) for k, v in raw_names.items()}

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    records: list[dict[str, Any]] = []

    for img_path in tqdm(image_paths, desc="Analyzing errors", unit="img"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_yolo_gt_boxes(labels_dir / f"{img_path.stem}.txt", w, h)

        pred_kwargs: dict[str, Any] = {
            "source": str(img_path),
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "verbose": False,
        }
        if device:
            pred_kwargs["device"] = device
        res = model.predict(**pred_kwargs)[0]

        preds: list[BoxItem] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, p_conf, p_cls in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
            ):
                preds.append(
                    BoxItem(
                        class_id=int(p_cls),
                        xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        confidence=float(p_conf),
                    )
                )

        tps, fps, fns = match_predictions_to_gt(preds, gts, iou_threshold=match_iou)
        if not fps and not fns:
            continue

        max_fp_conf = max((p.confidence for p in fps), default=0.0)
        records.append(
            {
                "image_path": img_path,
                "img": img,
                "tps": tps,
                "fps": fps,
                "fns": fns,
                "fp_count": len(fps),
                "fn_count": len(fns),
                "max_fp_conf": max_fp_conf,
                "fp_score": len(fps) + max_fp_conf,
                "fn_score": float(len(fns)),
            }
        )

    worst_fp = sorted([r for r in records if r["fp_count"] > 0], key=lambda r: r["fp_score"], reverse=True)[:top_k]
    worst_fn = sorted([r for r in records if r["fn_count"] > 0], key=lambda r: r["fn_score"], reverse=True)[:top_k]

    saved_files: list[dict[str, Any]] = []
    for prefix, bucket in [("fp", worst_fp), ("fn", worst_fn)]:
        for rank, rec in enumerate(bucket, start=1):
            vis = _draw_annotated_failure(rec["img"], rec["tps"], rec["fps"], rec["fns"], class_names)
            out_file = output_dir / f"{prefix}_{rank:02d}_{rec['image_path'].stem}.jpg"
            cv2.imwrite(str(out_file), vis)
            saved_files.append(
                {
                    "category": prefix,
                    "rank": rank,
                    "source_image": str(rec["image_path"]),
                    "saved_image": str(out_file),
                    "fp_count": rec["fp_count"],
                    "fn_count": rec["fn_count"],
                    "max_fp_conf": round(rec["max_fp_conf"], 4),
                }
            )

    summary = {
        "images_scanned": len(image_paths),
        "images_with_errors": len(records),
        "saved_failure_samples": len(saved_files),
        "samples": saved_files,
    }
    (output_dir / "error_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Error analysis complete | scanned=%d | with_errors=%d | saved=%d -> %s",
        len(image_paths),
        len(records),
        len(saved_files),
        output_dir,
    )
    return summary


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for error analysis."""
    parser = argparse.ArgumentParser(description="Collect worst FP/FN detection samples.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Trained model weights path.")
    parser.add_argument("--data", type=Path, default=DATA_YAML_PATH, help="Path to data.yaml.")
    parser.add_argument("--split", default="test", choices=["val", "test", "train"], help="Split to analyze.")
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional explicit images directory.")
    parser.add_argument("--labels-dir", type=Path, default=None, help="Optional explicit labels directory.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FAILURES_DIR, help="Output directory for failure samples.")
    parser.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--match-iou", type=float, default=0.50, help="GT matching IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--top-k", type=int, default=15, help="Max worst FP and FN images to save.")
    parser.add_argument("--device", default=None, help="Device override (e.g. 0, cpu).")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for failure analysis."""
    args = parse_args(argv)
    if args.images_dir is not None and args.labels_dir is not None:
        images_dir, labels_dir = args.images_dir, args.labels_dir
    else:
        images_dir, labels_dir = resolve_split_dirs(args.data, args.split)

    run_error_analysis(
        weights_path=args.weights,
        images_dir=images_dir,
        labels_dir=labels_dir,
        output_dir=args.output_dir,
        conf=args.conf,
        iou=args.iou,
        match_iou=args.match_iou,
        imgsz=args.imgsz,
        top_k=args.top_k,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
