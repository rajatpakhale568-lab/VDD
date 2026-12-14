from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from ml.src.dataset.constants import DATA_YAML_PATH, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Hugging Face source IDs:
# 0 crack, 1 dent, 2 glass_shatter, 3 lamp_broken, 4 scratch, 5 tire_flat
# VDD unified IDs:
# 0 scratch, 1 dent, 2 crack, 3 glass_shatter, 4 lamp_broken, 5 tire_flat
SOURCE_TO_VDD = {0: 2, 1: 1, 2: 3, 3: 4, 4: 0, 5: 5}


def prepare(source_root: Path, output_dir: Path) -> dict[str, int]:
    image_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    labels_copied = 0
    skipped = 0
    for split in ("train", "val"):
        source_images = source_root / "images" / split
        source_labels = source_root / "labels" / split
        if not source_images.is_dir():
            continue
        for source_image in sorted(source_images.iterdir()):
            if not source_image.is_file():
                continue
            stem = f"hf_{split}_{source_image.stem}"
            source_label = source_labels / f"{source_image.stem}.txt"
            if not source_label.is_file():
                skipped += 1
                continue

            target_image = image_dir / f"{stem}{source_image.suffix.lower()}"
            target_label = label_dir / f"{stem}.txt"
            shutil.copy2(source_image, target_image)

            mapped: list[str] = []
            for line in source_label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if not fields:
                    continue
                source_id = int(fields[0])
                if source_id not in SOURCE_TO_VDD:
                    raise ValueError(f"Unknown source class ID {source_id} in {source_label}")
                mapped.append(" ".join([str(SOURCE_TO_VDD[source_id]), *fields[1:]]))
            target_label.write_text("\n".join(mapped) + ("\n" if mapped else ""), encoding="utf-8")
            copied += 1
            labels_copied += 1

    return {"images": copied, "labels": labels_copied, "skipped_missing_labels": skipped}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Hugging Face YOLO damage dataset for VDD.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("ml/data/raw/autodamageiq-git"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = prepare(args.source, args.output)
    logger.info("Prepared Hugging Face dataset: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
