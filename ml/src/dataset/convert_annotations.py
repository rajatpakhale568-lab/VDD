"""Convert COCO JSON and Pascal VOC XML annotations into unified YOLO format.

Target unified classes (PLAN.md Section 6):
    0: scratch
    1: dent
    2: crack
    3: glass_shatter
    4: lamp_broken
    5: tire_flat
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import yaml
from tqdm import tqdm

from ml.src.dataset.constants import (
    CLASS_TO_ID,
    DAMAGE_CLASSES,
    DEFAULT_SYNONYM_MAP,
    IMAGE_EXTENSIONS,
    PROCESSED_DATA_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class ConversionStats:
    """Summary counters produced during annotation conversion."""

    images_processed: int = 0
    images_skipped_missing: int = 0
    images_skipped_empty: int = 0
    boxes_written: int = 0
    boxes_skipped_invalid: int = 0
    unmapped_labels: Counter[str] = field(default_factory=Counter)
    class_counts: Counter[str] = field(default_factory=Counter)


def normalize_label(raw_label: str) -> str:
    """Normalize a raw dataset class label for dictionary lookup."""
    return "_".join(raw_label.strip().lower().replace("-", "_").split())


def load_class_map(custom_map_path: Optional[Path] = None) -> dict[str, str]:
    """Load default synonym mappings merged with an optional JSON/YAML override file."""
    merged = {normalize_label(k): v for k, v in DEFAULT_SYNONYM_MAP.items()}
    for cls_name in DAMAGE_CLASSES:
        merged[cls_name] = cls_name

    if custom_map_path is not None:
        raw_text = custom_map_path.read_text(encoding="utf-8")
        if custom_map_path.suffix.lower() in {".yaml", ".yml"}:
            custom_data = yaml.safe_load(raw_text) or {}
        else:
            custom_data = json.loads(raw_text)
        for src, dst in custom_data.items():
            if dst not in CLASS_TO_ID:
                raise ValueError(
                    f"Custom mapping target '{dst}' is not in unified classes {DAMAGE_CLASSES}."
                )
            merged[normalize_label(str(src))] = dst
    return merged


def map_label_to_class_id(
    raw_label: str, class_map: dict[str, str]
) -> Optional[tuple[int, str]]:
    """Map a raw label name to `(class_id, unified_name)` or `None` if unmapped."""
    norm = normalize_label(raw_label)
    unified = class_map.get(norm)
    if unified is None or unified not in CLASS_TO_ID:
        return None
    return CLASS_TO_ID[unified], unified


def clamp_xyxy_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_width: int,
    img_height: int,
) -> Optional[tuple[float, float, float, float]]:
    """Convert pixel `(xmin, ymin, xmax, ymax)` box to normalized YOLO `(cx, cy, w, h)`."""
    if img_width <= 0 or img_height <= 0:
        return None

    x1 = max(0.0, min(float(xmin), float(img_width)))
    y1 = max(0.0, min(float(ymin), float(img_height)))
    x2 = max(0.0, min(float(xmax), float(img_width)))
    y2 = max(0.0, min(float(ymax), float(img_height)))

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0.0 or box_h <= 0.0:
        return None

    cx = (x1 + x2) / 2.0 / float(img_width)
    cy = (y1 + y2) / 2.0 / float(img_height)
    nw = box_w / float(img_width)
    nh = box_h / float(img_height)
    return (
        min(max(cx, 0.0), 1.0),
        min(max(cy, 0.0), 1.0),
        min(max(nw, 0.0), 1.0),
        min(max(nh, 0.0), 1.0),
    )


def coco_bbox_to_yolo(
    bbox: list[float] | tuple[float, float, float, float],
    img_width: int,
    img_height: int,
) -> Optional[tuple[float, float, float, float]]:
    """Convert COCO `[x_min, y_min, width, height]` box to normalized YOLO `(cx, cy, w, h)`."""
    if len(bbox) != 4:
        return None
    x_min, y_min, box_w, box_h = bbox
    if box_w <= 0 or box_h <= 0:
        return None
    return clamp_xyxy_to_yolo(
        x_min,
        y_min,
        x_min + box_w,
        y_min + box_h,
        img_width,
        img_height,
    )


def resolve_image_path(images_dir: Path, file_name: str) -> Optional[Path]:
    """Locate an image file inside `images_dir` by relative path or basename."""
    candidate = images_dir / file_name
    if candidate.is_file():
        return candidate
    basename_candidate = images_dir / Path(file_name).name
    if basename_candidate.is_file():
        return basename_candidate
    matches = list(images_dir.rglob(Path(file_name).name))
    for match in matches:
        if match.is_file():
            return match
    return None


def _write_yolo_pair(
    src_image: Path,
    yolo_lines: list[str],
    out_images_dir: Path,
    out_labels_dir: Path,
    prefix: str,
    copy_images: bool,
) -> None:
    """Write image (copied if requested) and corresponding YOLO `.txt` label file."""
    stem = f"{prefix}_{src_image.stem}" if prefix else src_image.stem
    dest_label = out_labels_dir / f"{stem}.txt"
    dest_label.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    if copy_images:
        dest_image = out_images_dir / f"{stem}{src_image.suffix.lower()}"
        if src_image.resolve() != dest_image.resolve():
            shutil.copy2(src_image, dest_image)


def convert_coco_to_yolo(
    coco_json_path: Path,
    images_dir: Path,
    output_dir: Path,
    class_map: dict[str, str],
    prefix: str = "",
    skip_empty: bool = False,
    copy_images: bool = True,
) -> ConversionStats:
    """Convert a COCO JSON annotation file to YOLO `.txt` label files."""
    data = json.loads(coco_json_path.read_text(encoding="utf-8"))
    categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    images = {img["id"]: img for img in data.get("images", [])}

    anns_by_image: dict[int, list[dict]] = {img_id: [] for img_id in images}
    for ann in data.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id in anns_by_image:
            anns_by_image[img_id].append(ann)

    out_images_dir = output_dir / "images"
    out_labels_dir = output_dir / "labels"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    stats = ConversionStats()
    for img_id, img_info in tqdm(images.items(), desc="Converting COCO", unit="img"):
        src_image = resolve_image_path(images_dir, str(img_info["file_name"]))
        if src_image is None:
            stats.images_skipped_missing += 1
            continue

        width = int(img_info.get("width") or 0)
        height = int(img_info.get("height") or 0)
        if width <= 0 or height <= 0:
            loaded = cv2.imread(str(src_image))
            if loaded is None:
                stats.images_skipped_missing += 1
                continue
            height, width = loaded.shape[:2]

        yolo_lines: list[str] = []
        for ann in anns_by_image.get(img_id, []):
            raw_cat = categories.get(ann.get("category_id"), "")
            mapped = map_label_to_class_id(str(raw_cat), class_map)
            if mapped is None:
                stats.unmapped_labels[str(raw_cat)] += 1
                continue

            class_id, unified_name = mapped
            bbox = ann.get("bbox")
            if not bbox:
                stats.boxes_skipped_invalid += 1
                continue

            yolo_box = coco_bbox_to_yolo(bbox, width, height)
            if yolo_box is None:
                stats.boxes_skipped_invalid += 1
                continue

            cx, cy, bw, bh = yolo_box
            yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            stats.boxes_written += 1
            stats.class_counts[unified_name] += 1

        if skip_empty and not yolo_lines:
            stats.images_skipped_empty += 1
            continue

        _write_yolo_pair(src_image, yolo_lines, out_images_dir, out_labels_dir, prefix, copy_images)
        stats.images_processed += 1

    return stats


def _find_voc_image(xml_path: Path, filename_text: str, images_dir: Path) -> Optional[Path]:
    """Find the image matching a Pascal VOC XML file."""
    if filename_text:
        found = resolve_image_path(images_dir, filename_text)
        if found is not None:
            return found

    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{xml_path.stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def convert_voc_to_yolo(
    voc_dir: Path,
    images_dir: Path,
    output_dir: Path,
    class_map: dict[str, str],
    prefix: str = "",
    skip_empty: bool = False,
    copy_images: bool = True,
) -> ConversionStats:
    """Convert a directory of Pascal VOC XML files to YOLO `.txt` label files."""
    xml_files = sorted(voc_dir.rglob("*.xml"))
    out_images_dir = output_dir / "images"
    out_labels_dir = output_dir / "labels"
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    stats = ConversionStats()
    for xml_path in tqdm(xml_files, desc="Converting VOC", unit="xml"):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename_text = (root.findtext("filename") or "").strip()
        src_image = _find_voc_image(xml_path, filename_text, images_dir)
        if src_image is None:
            stats.images_skipped_missing += 1
            continue

        size_node = root.find("size")
        width = int(float(size_node.findtext("width") or 0)) if size_node is not None else 0
        height = int(float(size_node.findtext("height") or 0)) if size_node is not None else 0
        if width <= 0 or height <= 0:
            loaded = cv2.imread(str(src_image))
            if loaded is None:
                stats.images_skipped_missing += 1
                continue
            height, width = loaded.shape[:2]

        yolo_lines: list[str] = []
        for obj in root.findall("object"):
            raw_name = (obj.findtext("name") or "").strip()
            mapped = map_label_to_class_id(raw_name, class_map)
            if mapped is None:
                stats.unmapped_labels[raw_name] += 1
                continue

            bndbox = obj.find("bndbox")
            if bndbox is None:
                stats.boxes_skipped_invalid += 1
                continue

            try:
                xmin = float(bndbox.findtext("xmin") or 0.0)
                ymin = float(bndbox.findtext("ymin") or 0.0)
                xmax = float(bndbox.findtext("xmax") or 0.0)
                ymax = float(bndbox.findtext("ymax") or 0.0)
            except ValueError:
                stats.boxes_skipped_invalid += 1
                continue

            yolo_box = clamp_xyxy_to_yolo(xmin, ymin, xmax, ymax, width, height)
            if yolo_box is None:
                stats.boxes_skipped_invalid += 1
                continue

            class_id, unified_name = mapped
            cx, cy, bw, bh = yolo_box
            yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            stats.boxes_written += 1
            stats.class_counts[unified_name] += 1

        if skip_empty and not yolo_lines:
            stats.images_skipped_empty += 1
            continue

        _write_yolo_pair(src_image, yolo_lines, out_images_dir, out_labels_dir, prefix, copy_images)
        stats.images_processed += 1

    return stats


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for annotation conversion."""
    parser = argparse.ArgumentParser(
        description="Convert COCO JSON or Pascal VOC XML annotations to unified YOLO format."
    )
    parser.add_argument(
        "--format",
        choices=["coco", "voc"],
        required=True,
        help="Input annotation format.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Path to COCO JSON file or directory containing Pascal VOC XML files.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory containing source images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified",
        help="Output directory where images/ and labels/ will be written.",
    )
    parser.add_argument(
        "--class-map",
        type=Path,
        default=None,
        help="Optional JSON/YAML file mapping custom dataset labels to unified classes.",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional filename prefix to avoid collisions when merging multiple datasets.",
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Skip writing images that have zero valid mapped bounding boxes.",
    )
    parser.add_argument(
        "--no-copy-images",
        action="store_true",
        help="Only write YOLO label files without copying images.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for converting annotations."""
    args = parse_args(argv)
    class_map = load_class_map(args.class_map)
    copy_images = not args.no_copy_images

    if args.format == "coco":
        stats = convert_coco_to_yolo(
            coco_json_path=args.annotations,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            class_map=class_map,
            prefix=args.prefix,
            skip_empty=args.skip_empty,
            copy_images=copy_images,
        )
    else:
        stats = convert_voc_to_yolo(
            voc_dir=args.annotations,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            class_map=class_map,
            prefix=args.prefix,
            skip_empty=args.skip_empty,
            copy_images=copy_images,
        )

    logger.info(
        "Conversion complete | images=%d | boxes=%d | missing_imgs=%d | skipped_empty=%d | invalid_boxes=%d",
        stats.images_processed,
        stats.boxes_written,
        stats.images_skipped_missing,
        stats.images_skipped_empty,
        stats.boxes_skipped_invalid,
    )
    logger.info("Unified class counts: %s", dict(stats.class_counts))
    if stats.unmapped_labels:
        logger.warning("Unmapped labels skipped: %s", dict(stats.unmapped_labels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
