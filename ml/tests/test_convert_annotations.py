"""Pytest suite for COCO/VOC -> YOLO annotation conversion."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.src.dataset.constants import CLASS_TO_ID
from ml.src.dataset.convert_annotations import (
    coco_bbox_to_yolo,
    convert_coco_to_yolo,
    convert_voc_to_yolo,
    load_class_map,
    map_label_to_class_id,
)


def _create_dummy_image(path: Path, width: int = 200, height: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_coco_bbox_to_yolo_normalizes_and_clamps() -> None:
    # Box from (50, 20) with size (100, 40) on 200x100 image -> cx=0.5, cy=0.4, w=0.5, h=0.4
    result = coco_bbox_to_yolo([50.0, 20.0, 100.0, 40.0], img_width=200, img_height=100)
    assert result == pytest.approx((0.5, 0.4, 0.5, 0.4), abs=1e-6)

    # Box extending outside bounds is clamped into [0, 1]
    clamped = coco_bbox_to_yolo([-10.0, 0.0, 60.0, 120.0], img_width=200, img_height=100)
    assert clamped == pytest.approx((0.125, 0.5, 0.25, 1.0), abs=1e-6)

    # Zero-area boxes return None
    assert coco_bbox_to_yolo([10.0, 10.0, 0.0, 20.0], 200, 100) is None


def test_label_mapping_synonyms_and_custom_override(tmp_path: Path) -> None:
    custom_map_file = tmp_path / "custom_map.json"
    custom_map_file.write_text(json.dumps({"bumper_scrape": "scratch"}), encoding="utf-8")

    class_map = load_class_map(custom_map_file)
    assert map_label_to_class_id("Glass Shatter", class_map) == (
        CLASS_TO_ID["glass_shatter"],
        "glass_shatter",
    )
    assert map_label_to_class_id("flat-tyre", class_map) == (
        CLASS_TO_ID["tire_flat"],
        "tire_flat",
    )
    assert map_label_to_class_id("bumper_scrape", class_map) == (
        CLASS_TO_ID["scratch"],
        "scratch",
    )
    assert map_label_to_class_id("unknown_part", class_map) is None


def test_convert_coco_to_yolo_end_to_end(tmp_path: Path) -> None:
    images_dir = tmp_path / "raw_images"
    out_dir = tmp_path / "yolo_out"
    _create_dummy_image(images_dir / "car_01.jpg", width=200, height=100)

    coco_payload = {
        "images": [{"id": 1, "file_name": "car_01.jpg", "width": 200, "height": 100}],
        "categories": [
            {"id": 10, "name": "dent"},
            {"id": 11, "name": "broken_headlight"},
            {"id": 12, "name": "ignored_background_obj"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [20, 10, 40, 20]},
            {"id": 2, "image_id": 1, "category_id": 11, "bbox": [100, 50, 50, 25]},
            {"id": 3, "image_id": 1, "category_id": 12, "bbox": [0, 0, 10, 10]},
        ],
    }
    coco_json = tmp_path / "annotations.json"
    coco_json.write_text(json.dumps(coco_payload), encoding="utf-8")

    stats = convert_coco_to_yolo(
        coco_json_path=coco_json,
        images_dir=images_dir,
        output_dir=out_dir,
        class_map=load_class_map(),
        prefix="ds1",
    )

    assert stats.images_processed == 1
    assert stats.boxes_written == 2
    assert stats.unmapped_labels["ignored_background_obj"] == 1

    label_file = out_dir / "labels" / "ds1_car_01.txt"
    assert label_file.is_file()
    assert (out_dir / "images" / "ds1_car_01.jpg").is_file()

    lines = label_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    parts0 = lines[0].split()
    assert int(parts0[0]) == CLASS_TO_ID["dent"]
    assert [float(v) for v in parts0[1:]] == pytest.approx([0.2, 0.2, 0.2, 0.2], abs=1e-5)

    parts1 = lines[1].split()
    assert int(parts1[0]) == CLASS_TO_ID["lamp_broken"]
    assert [float(v) for v in parts1[1:]] == pytest.approx([0.625, 0.625, 0.25, 0.25], abs=1e-5)


def test_convert_voc_to_yolo_end_to_end(tmp_path: Path) -> None:
    images_dir = tmp_path / "voc_images"
    voc_dir = tmp_path / "voc_xml"
    out_dir = tmp_path / "voc_yolo"
    voc_dir.mkdir(parents=True, exist_ok=True)
    _create_dummy_image(images_dir / "car_02.png", width=400, height=200)

    xml_content = """<annotation>
  <filename>car_02.png</filename>
  <size><width>400</width><height>200</height><depth>3</depth></size>
  <object>
    <name>crack</name>
    <bndbox><xmin>100</xmin><ymin>50</ymin><xmax>300</xmax><ymax>150</ymax></bndbox>
  </object>
</annotation>
"""
    (voc_dir / "car_02.xml").write_text(xml_content, encoding="utf-8")

    stats = convert_voc_to_yolo(
        voc_dir=voc_dir,
        images_dir=images_dir,
        output_dir=out_dir,
        class_map=load_class_map(),
    )

    assert stats.images_processed == 1
    assert stats.boxes_written == 1
    lines = (out_dir / "labels" / "car_02.txt").read_text(encoding="utf-8").strip().splitlines()
    parts = lines[0].split()
    assert int(parts[0]) == CLASS_TO_ID["crack"]
    assert [float(v) for v in parts[1:]] == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-5)
