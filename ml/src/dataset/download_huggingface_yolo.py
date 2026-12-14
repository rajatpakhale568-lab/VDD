from __future__ import annotations

import argparse
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests
from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DATASET_REPO = "tugberkkalay/autodamageiq-vehicle-damage-dataset"
CLASS_ID_MAP = {0: 2, 1: 1, 2: 3, 3: 4, 4: 0, 5: 5}


def remap_yolo_label(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    mapped_lines: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        source_id = int(fields[0])
        if source_id not in CLASS_ID_MAP:
            raise ValueError(f"Unknown dataset class ID {source_id} in {source}")
        mapped_lines.append(" ".join([str(CLASS_ID_MAP[source_id]), *fields[1:]]))
    destination.write_text("\n".join(mapped_lines) + ("\n" if mapped_lines else ""), encoding="utf-8")


def download_file(url: str, destination: Path, retries: int = 8) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 100:
        return True
    destination.unlink(missing_ok=True)

    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with destination.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if destination.stat().st_size > 100:
                return True
        except (requests.RequestException, OSError) as exc:
            logger.warning("Download retry %d/%d failed for %s: %s", attempt + 1, retries, destination.name, exc)
            destination.unlink(missing_ok=True)
            time.sleep(min(10, 2 ** attempt))
            try:
                subprocess.run(
                    [
                        "curl.exe",
                        "--http1.1",
                        "-L",
                        "--retry",
                        "3",
                        "--retry-all-errors",
                        "--retry-delay",
                        "2",
                        "--fail",
                        url,
                        "-o",
                        str(destination),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if destination.is_file() and destination.stat().st_size > 100:
                    return True
            except (subprocess.CalledProcessError, FileNotFoundError):
                destination.unlink(missing_ok=True)
    return False


def download_dataset(output_dir: Path, workers: int = 8, limit: int | None = None) -> dict[str, int]:
    manifest_path = output_dir.parent / "autodamageiq-file-list.txt"
    if manifest_path.is_file():
        files = manifest_path.read_text(encoding="utf-8").splitlines()
    else:
        api = HfApi()
        files = api.list_repo_files(DATASET_REPO, repo_type="dataset")
    image_files = [item for item in files if item.startswith("images/") and item.endswith(".jpg")]
    label_files = [item for item in files if item.startswith("labels/") and item.endswith(".txt")]
    if limit is not None:
        image_files = image_files[:limit]

    allowed_stems = {Path(item).stem for item in image_files}
    label_files = [item for item in label_files if Path(item).stem in allowed_stems]
    base_url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/"

    image_output = output_dir / "images"
    label_output = output_dir / "labels"
    total = len(image_files)
    completed = 0
    failed: list[str] = []

    def work(image_item: str) -> tuple[bool, str]:
        relative = Path(image_item)
        destination = output_dir / relative
        ok = download_file(base_url + image_item, destination)
        if not ok:
            return False, image_item
        stem = relative.stem
        split = relative.parent.name
        label_item = f"labels/{split}/{stem}.txt"
        label_url = base_url + label_item
        label_temp = output_dir / "_labels" / split / f"{stem}.txt"
        if not download_file(label_url, label_temp, retries=8):
            return False, label_item
        remap_yolo_label(label_temp, label_output / split / f"{stem}.txt")
        label_temp.unlink(missing_ok=True)
        return True, image_item

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(work, item) for item in image_files]
        for future in as_completed(futures):
            ok, item = future.result()
            completed += 1
            if not ok:
                failed.append(item)
            if completed % 100 == 0 or completed == total:
                logger.info("Download progress: %d/%d", completed, total)

    result = {
        "images_requested": total,
        "images_downloaded": sum(1 for item in image_files if (output_dir / item).is_file()),
        "labels_downloaded": sum(1 for item in label_files if (label_output / Path(item).parent.name / f"{Path(item).stem}.txt").is_file()),
        "failed": len(failed),
    }
    if failed:
        logger.warning("Failed downloads: %d (first: %s)", len(failed), failed[0])
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and remap public Hugging Face YOLO vehicle damage dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("ml/data/raw/autodamageiq"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = download_dataset(args.output_dir, workers=args.workers, limit=args.limit)
    logger.info("Download summary: %s", result)
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
