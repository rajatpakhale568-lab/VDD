"""Clean raw/converted image datasets by removing corrupt files and duplicates.

Performs:
1. Corrupt image detection (zero-byte files, unreadable/undecodable images) and
   optional YOLO label sanity verification.
2. Exact duplicate removal via SHA-256 file hashing.
3. Near-duplicate removal via 64-bit perceptual difference hash (dHash) with a
   configurable Hamming distance threshold.
4. Structured JSON audit logging of all removed files and their reasons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from ml.src.dataset.constants import DAMAGE_CLASSES, IMAGE_EXTENSIONS, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class RemovalRecord:
    """Record describing a single removed (or flagged) file."""

    file_path: str
    label_path: Optional[str]
    reason: str
    detail: str
    duplicate_of: Optional[str] = None


@dataclass
class CleaningReport:
    """Aggregated summary of dataset cleaning results."""

    total_scanned: int = 0
    retained: int = 0
    removed_corrupt: int = 0
    removed_exact_duplicates: int = 0
    removed_near_duplicates: int = 0
    dry_run: bool = False
    removals: list[RemovalRecord] = field(default_factory=list)


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Compute Hamming distance between two integer bit-hashes."""
    return (hash_a ^ hash_b).bit_count()


def validate_yolo_label_file(label_path: Path, num_classes: int) -> Optional[str]:
    """Validate YOLO `.txt` label syntax; return an error string if malformed."""
    if not label_path.is_file():
        return None
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return None

    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            return f"line {line_no}: expected 5 fields, got {len(parts)}"
        try:
            cls_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            return f"line {line_no}: non-numeric token"

        if cls_id < 0 or cls_id >= num_classes:
            return f"line {line_no}: class_id {cls_id} out of range [0, {num_classes - 1}]"
        cx, cy, bw, bh = coords
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            return f"line {line_no}: normalized bbox out of bounds ({cx}, {cy}, {bw}, {bh})"
    return None


def _paired_label_path(image_path: Path, images_dir: Path, labels_dir: Optional[Path]) -> Optional[Path]:
    """Resolve the paired YOLO `.txt` label path for an image if `labels_dir` exists."""
    if labels_dir is None or not labels_dir.exists():
        return None
    rel = image_path.relative_to(images_dir)
    candidate = (labels_dir / rel).with_suffix(".txt")
    return candidate if candidate.is_file() else None


def clean_dataset(
    images_dir: Path,
    labels_dir: Optional[Path] = None,
    dhash_threshold: int = 4,
    dry_run: bool = False,
    report_path: Optional[Path] = None,
) -> CleaningReport:
    """Scan `images_dir`, remove corrupt/duplicate images (and paired labels), and log results."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")

    image_paths = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    report = CleaningReport(total_scanned=len(image_paths), dry_run=dry_run)
    seen_sha256: dict[str, Path] = {}
    seen_dhashes: list[tuple[int, Path]] = []
    num_classes = len(DAMAGE_CLASSES)

    for img_path in tqdm(image_paths, desc="Cleaning images", unit="img"):
        lbl_path = _paired_label_path(img_path, images_dir, labels_dir)
        removal_reason: Optional[str] = None
        removal_detail = ""
        duplicate_of: Optional[str] = None

        if img_path.stat().st_size == 0:
            removal_reason = "corrupt_image"
            removal_detail = "zero-byte file"
        else:
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0 or img.shape[0] <= 0 or img.shape[1] <= 0:
                removal_reason = "corrupt_image"
                removal_detail = "unreadable or invalid image payload"
            elif lbl_path is not None:
                lbl_err = validate_yolo_label_file(lbl_path, num_classes=num_classes)
                if lbl_err is not None:
                    removal_reason = "corrupt_label"
                    removal_detail = lbl_err

        if removal_reason is None:
            sha = compute_sha256(img_path)
            if sha in seen_sha256:
                removal_reason = "exact_duplicate"
                removal_detail = f"sha256={sha[:12]}"
                duplicate_of = str(seen_sha256[sha])
            else:
                seen_sha256[sha] = img_path

        if removal_reason is None and dhash_threshold >= 0:
            dhash_val = compute_dhash(img)
            for existing_hash, existing_path in seen_dhashes:
                dist = hamming_distance(dhash_val, existing_hash)
                if dist <= dhash_threshold:
                    removal_reason = "near_duplicate"
                    removal_detail = f"dhash_hamming={dist} <= {dhash_threshold}"
                    duplicate_of = str(existing_path)
                    break
            if removal_reason is None:
                seen_dhashes.append((dhash_val, img_path))

        if removal_reason is not None:
            record = RemovalRecord(
                file_path=str(img_path),
                label_path=str(lbl_path) if lbl_path is not None else None,
                reason=removal_reason,
                detail=removal_detail,
                duplicate_of=duplicate_of,
            )
            report.removals.append(record)
            if removal_reason in {"corrupt_image", "corrupt_label"}:
                report.removed_corrupt += 1
            elif removal_reason == "exact_duplicate":
                report.removed_exact_duplicates += 1
            elif removal_reason == "near_duplicate":
                report.removed_near_duplicates += 1

            logger.info(
                "%s [%s] %s (%s)",
                "[DRY-RUN] Would remove" if dry_run else "Removed",
                removal_reason,
                img_path.name,
                removal_detail,
            )

            if not dry_run:
                img_path.unlink(missing_ok=True)
                if lbl_path is not None:
                    lbl_path.unlink(missing_ok=True)
        else:
            report.retained += 1

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(report)
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Cleaning audit report saved to %s", report_path)

    return report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset cleaning."""
    parser = argparse.ArgumentParser(
        description="Remove corrupt images, exact duplicates, and near-duplicates."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified" / "images",
        help="Directory containing images to clean.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified" / "labels",
        help="Optional paired YOLO labels directory.",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=4,
        help="Hamming distance threshold for near-duplicate removal (set -1 to disable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log files that would be removed without deleting them.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROCESSED_DATA_DIR / "unified" / "cleaning_report.json",
        help="Output path for the JSON cleaning audit log.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for cleaning images and labels."""
    args = parse_args(argv)
    labels_dir = args.labels_dir if args.labels_dir.exists() else None
    report = clean_dataset(
        images_dir=args.images_dir,
        labels_dir=labels_dir,
        dhash_threshold=args.dhash_threshold,
        dry_run=args.dry_run,
        report_path=args.report,
    )
    logger.info(
        "Cleaning summary | scanned=%d | retained=%d | corrupt=%d | exact_dup=%d | near_dup=%d",
        report.total_scanned,
        report.retained,
        report.removed_corrupt,
        report.removed_exact_duplicates,
        report.removed_near_duplicates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
