"""Dataset download and layout verification utilities for VDD.

Supports:
- Kaggle datasets via KAGGLE_USERNAME and KAGGLE_KEY environment variables.
- Roboflow Universe datasets via ROBOFLOW_API_KEY (and workspace/project/version).
- CarDD manual download instructions and local structure verification.

No API keys or secrets are hardcoded; all credentials are read from `.env` or
process environment variables.
"""

from __future__ import annotations

import argparse
import logging
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

from ml.src.dataset.constants import IMAGE_EXTENSIONS, PROJECT_ROOT, RAW_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata describing a supported raw dataset source."""

    name: str
    target_dir: Path
    license_note: str
    auto_download: bool
    instructions: str


DATASET_SPECS: dict[str, DatasetSpec] = {
    "cardd": DatasetSpec(
        name="CarDD (Car Damage Detection)",
        target_dir=RAW_DATA_DIR / "cardd",
        license_note="Academic / non-commercial terms; verify LICENSE in archive (docs/dataset.md).",
        auto_download=False,
        instructions=(
            "1. Visit https://cardd-ustc.github.io/ and accept the dataset usage terms.\n"
            "2. Download the CarDD_COCO archive.\n"
            "3. Extract contents into ml/data/raw/cardd/ (annotations/, train2017/, val2017/, test2017/)."
        ),
    ),
    "kaggle": DatasetSpec(
        name="Kaggle Vehicle Damage Datasets",
        target_dir=RAW_DATA_DIR / "kaggle",
        license_note="Dataset-specific (check Kaggle dataset page and record in docs/dataset.md).",
        auto_download=True,
        instructions=(
            "Set KAGGLE_USERNAME and KAGGLE_KEY in .env, then run:\n"
            "python -m ml.src.dataset.download_data --dataset kaggle --kaggle-slug <owner/dataset>"
        ),
    ),
    "roboflow": DatasetSpec(
        name="Roboflow Universe Vehicle Damage",
        target_dir=RAW_DATA_DIR / "roboflow",
        license_note="Project-specific (commonly CC BY 4.0 / MIT; record in docs/dataset.md).",
        auto_download=True,
        instructions=(
            "Set ROBOFLOW_API_KEY, ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT, and ROBOFLOW_VERSION in .env, then run:\n"
            "python -m ml.src.dataset.download_data --dataset roboflow"
        ),
    ),
}


def count_images_in_dir(directory: Path) -> int:
    """Count image files recursively under `directory`."""
    if not directory.exists():
        return 0
    return sum(
        1
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def extract_zip(zip_path: Path, extract_to: Path, remove_zip: bool = False) -> None:
    """Safely extract a zip archive into `extract_to`, preventing path traversal."""
    extract_to.mkdir(parents=True, exist_ok=True)
    target_root = extract_to.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_root / member.filename).resolve()
            if not str(member_path).startswith(str(target_root)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(target_root)

    logger.info("Extracted %s -> %s", zip_path.name, extract_to)
    if remove_zip:
        zip_path.unlink(missing_ok=True)


def download_file_stream(
    url: str,
    dest_path: Path,
    auth: Optional[tuple[str, str]] = None,
    timeout: int = 60,
) -> Path:
    """Stream a remote file to disk with basic HTTP status validation."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, auth=auth, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with dest_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return dest_path


def download_kaggle_dataset(
    dataset_slug: str,
    output_dir: Path,
    username: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Path:
    """Download and extract a Kaggle dataset using Kaggle REST API credentials."""
    user = username or os.getenv("KAGGLE_USERNAME", "").strip()
    key = api_key or os.getenv("KAGGLE_KEY", "").strip()
    if not user or not key:
        raise EnvironmentError(
            "Missing KAGGLE_USERNAME or KAGGLE_KEY. Set both in .env (see .env.example)."
        )
    if "/" not in dataset_slug:
        raise ValueError(
            f"Invalid Kaggle slug '{dataset_slug}'. Expected format '<owner>/<dataset>'."
        )

    owner, slug = dataset_slug.split("/", 1)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
    dataset_dir = output_dir / slug
    zip_path = dataset_dir / f"{slug}.zip"

    logger.info("Downloading Kaggle dataset '%s' into %s ...", dataset_slug, dataset_dir)
    download_file_stream(url, zip_path, auth=(user, key))
    extract_zip(zip_path, dataset_dir, remove_zip=True)
    return dataset_dir


def download_roboflow_dataset(
    workspace: Optional[str],
    project: Optional[str],
    version: Optional[str],
    export_format: str,
    output_dir: Path,
    api_key: Optional[str] = None,
) -> Path:
    """Download and extract a dataset version from Roboflow Universe."""
    key = api_key or os.getenv("ROBOFLOW_API_KEY", "").strip()
    ws = workspace or os.getenv("ROBOFLOW_WORKSPACE", "").strip()
    proj = project or os.getenv("ROBOFLOW_PROJECT", "").strip()
    ver = version or os.getenv("ROBOFLOW_VERSION", "1").strip()

    if not key:
        raise EnvironmentError(
            "Missing ROBOFLOW_API_KEY. Set it in .env (see .env.example)."
        )
    if not ws or not proj:
        raise ValueError(
            "Roboflow workspace and project must be provided via CLI flags or .env "
            "(ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT)."
        )

    meta_url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/{export_format}"
    logger.info("Requesting Roboflow export metadata for %s/%s v%s ...", ws, proj, ver)
    resp = requests.get(meta_url, params={"api_key": key}, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    export_info = payload.get("export") or {}
    download_link = export_info.get("link")
    if not download_link:
        raise RuntimeError(
            f"Roboflow export link missing in API response for {ws}/{proj} v{ver}."
        )

    dataset_dir = output_dir / f"{proj}_v{ver}"
    zip_path = dataset_dir / f"{proj}_v{ver}.zip"
    logger.info("Downloading Roboflow archive to %s ...", dataset_dir)
    download_file_stream(download_link, zip_path)
    extract_zip(zip_path, dataset_dir, remove_zip=True)
    return dataset_dir


def check_datasets(selected: str) -> None:
    """Print local status, env readiness, and manual instructions for datasets."""
    targets = list(DATASET_SPECS.keys()) if selected == "all" else [selected]
    for key in targets:
        spec = DATASET_SPECS[key]
        spec.target_dir.mkdir(parents=True, exist_ok=True)
        img_count = count_images_in_dir(spec.target_dir)
        logger.info("[%s] %s", key.upper(), spec.name)
        logger.info("  Target dir : %s", spec.target_dir)
        logger.info("  Images     : %d", img_count)
        logger.info("  License    : %s", spec.license_note)
        if not spec.auto_download and img_count == 0:
            logger.info("  Manual steps:\n%s", spec.instructions)

    kaggle_ready = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    roboflow_ready = bool(os.getenv("ROBOFLOW_API_KEY"))
    logger.info(
        "Env credentials -> Kaggle: %s | Roboflow: %s",
        "configured" if kaggle_ready else "not set",
        "configured" if roboflow_ready else "not set",
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset download and checks."""
    parser = argparse.ArgumentParser(
        description="Download or verify raw vehicle damage datasets for VDD."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "cardd", "kaggle", "roboflow"],
        default="all",
        help="Which dataset source to check or download.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify directory structure, local image counts, and env configuration without downloading.",
    )
    parser.add_argument(
        "--kaggle-slug",
        default="",
        help="Kaggle dataset slug in '<owner>/<dataset>' format.",
    )
    parser.add_argument("--roboflow-workspace", default="", help="Roboflow workspace slug.")
    parser.add_argument("--roboflow-project", default="", help="Roboflow project slug.")
    parser.add_argument("--roboflow-version", default="", help="Roboflow dataset version.")
    parser.add_argument(
        "--roboflow-format",
        default="coco",
        help="Roboflow export format (default: coco).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for dataset downloading and verification."""
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args(argv)

    if args.check:
        check_datasets(args.dataset)
        return 0

    if args.dataset in ("all", "cardd"):
        spec = DATASET_SPECS["cardd"]
        spec.target_dir.mkdir(parents=True, exist_ok=True)
        if count_images_in_dir(spec.target_dir) == 0:
            logger.warning(
                "CarDD requires manual download due to dataset terms.\n%s\nSee docs/dataset.md.",
                spec.instructions,
            )
        else:
            logger.info("CarDD already present at %s.", spec.target_dir)

    if args.dataset in ("all", "kaggle"):
        if args.kaggle_slug:
            download_kaggle_dataset(args.kaggle_slug, DATASET_SPECS["kaggle"].target_dir)
        elif args.dataset == "kaggle":
            logger.error("Provide --kaggle-slug <owner>/<dataset> to download from Kaggle.")
            return 1

    if args.dataset in ("all", "roboflow"):
        has_roboflow_target = bool(
            args.roboflow_workspace or os.getenv("ROBOFLOW_WORKSPACE")
        ) and bool(args.roboflow_project or os.getenv("ROBOFLOW_PROJECT"))
        if has_roboflow_target:
            download_roboflow_dataset(
                workspace=args.roboflow_workspace or None,
                project=args.roboflow_project or None,
                version=args.roboflow_version or None,
                export_format=args.roboflow_format,
                output_dir=DATASET_SPECS["roboflow"].target_dir,
            )
        elif args.dataset == "roboflow":
            logger.error(
                "Provide --roboflow-workspace and --roboflow-project (or set them in .env)."
            )
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
