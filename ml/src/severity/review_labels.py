"""Manual review and verification tool for weak severity crop labels.

Samples rows from `ml/data/severity/labels.csv`, lets a reviewer accept or
correct each weak label, optionally moves crop files into corrected class
folders, and writes `ml/data/severity/labels_verified.csv`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Optional

import cv2
import pandas as pd

from ml.src.severity.make_crops import DEFAULT_SEVERITY_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

VALID_LABELS: tuple[str, ...] = ("minor", "moderate", "severe")


def sample_for_review(
    df: pd.DataFrame,
    sample_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a balanced stratified sample across `severity_label` for manual review."""
    if len(df) <= sample_size:
        return df.copy().reset_index(drop=True)

    per_class = max(1, sample_size // max(1, df["severity_label"].nunique()))
    parts: list[pd.DataFrame] = []
    for _, group in df.groupby("severity_label", sort=True):
        take = min(len(group), per_class)
        parts.append(group.sample(n=take, random_state=seed))

    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < sample_size:
        remaining = df.loc[~df["crop_path"].isin(sampled["crop_path"])]
        extra = remaining.sample(n=min(sample_size - len(sampled), len(remaining)), random_state=seed)
        sampled = pd.concat([sampled, extra], ignore_index=True)
    return sampled.head(sample_size).reset_index(drop=True)


def _sync_crop_folder(
    data_dir: Path,
    crop_rel_path: str,
    split: str,
    new_label: str,
) -> str:
    """Move a crop image into `<data_dir>/<split>/<new_label>/` and return new relative path."""
    src = data_dir / crop_rel_path
    dest_dir = data_dir / split / new_label
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if src.is_file() and src.resolve() != dest.resolve():
        shutil.move(str(src), str(dest))
    return dest.relative_to(data_dir).as_posix()


def review_weak_labels(
    data_dir: Path = DEFAULT_SEVERITY_DATA_DIR,
    labels_csv: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    sample_size: int = 50,
    seed: int = 42,
    show_images: bool = False,
    auto_accept: bool = False,
    corrections_json: Optional[Path] = None,
    sync_folders: bool = True,
) -> Path:
    """Review sampled weak labels interactively or via JSON overrides and save `labels_verified.csv`."""
    src_csv = labels_csv or (data_dir / "labels.csv")
    dest_csv = output_csv or (data_dir / "labels_verified.csv")
    if not src_csv.is_file():
        raise FileNotFoundError(f"Weak labels CSV not found: {src_csv}")

    df = pd.read_csv(src_csv)
    if df.empty:
        raise ValueError(f"No rows found in {src_csv}")

    corrections: dict[str, str] = {}
    if corrections_json is not None and corrections_json.is_file():
        corrections = json.loads(corrections_json.read_text(encoding="utf-8"))

    sample_df = sample_for_review(df, sample_size=sample_size, seed=seed)
    verified_rows: list[dict] = []

    shortcut_map = {"0": "minor", "1": "moderate", "2": "severe", "m": "minor", "o": "moderate", "s": "severe"}

    for idx, row in sample_df.iterrows():
        row_dict = row.to_dict()
        weak_label = str(row_dict["severity_label"])
        crop_rel = str(row_dict["crop_path"])
        crop_abs = data_dir / crop_rel

        if crop_rel in corrections:
            chosen = corrections[crop_rel]
        elif auto_accept:
            chosen = weak_label
        else:
            if show_images and crop_abs.is_file():
                img = cv2.imread(str(crop_abs))
                if img is not None:
                    cv2.imshow(f"Review [{idx + 1}/{len(sample_df)}] - {weak_label}", img)
                    cv2.waitKey(1)

            print(
                f"\n[{idx + 1}/{len(sample_df)}] {crop_rel} | type={row_dict['damage_type']} "
                f"| area={row_dict['area_ratio']:.4f} | score={row_dict['rule_score']:.3f} "
                f"| weak={weak_label}"
            )
            ans = input("  Label [Enter=keep | 0=minor | 1=moderate | 2=severe | x=skip | q=quit]: ").strip().lower()
            if show_images:
                cv2.destroyAllWindows()

            if ans == "q":
                break
            if ans == "x":
                continue
            if ans == "":
                chosen = weak_label
            elif ans in shortcut_map:
                chosen = shortcut_map[ans]
            elif ans in VALID_LABELS:
                chosen = ans
            else:
                print(f"  Unrecognized input '{ans}', keeping '{weak_label}'.")
                chosen = weak_label

        if chosen not in VALID_LABELS:
            raise ValueError(f"Invalid verified label '{chosen}'; expected one of {VALID_LABELS}.")

        was_corrected = chosen != weak_label
        if sync_folders and was_corrected:
            row_dict["crop_path"] = _sync_crop_folder(
                data_dir=data_dir,
                crop_rel_path=crop_rel,
                split=str(row_dict["split"]),
                new_label=chosen,
            )

        row_dict["severity_label"] = chosen
        row_dict["weak_label"] = weak_label
        row_dict["was_corrected"] = was_corrected
        verified_rows.append(row_dict)

    out_df = pd.DataFrame(verified_rows)
    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(dest_csv, index=False)
    corrected_count = int(out_df["was_corrected"].sum()) if not out_df.empty else 0
    logger.info(
        "Saved %d verified rows (%d corrected) -> %s",
        len(out_df),
        corrected_count,
        dest_csv,
    )
    return dest_csv


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for weak label review."""
    parser = argparse.ArgumentParser(description="Manually review and correct weak severity labels.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SEVERITY_DATA_DIR, help="Severity dataset root.")
    parser.add_argument("--labels-csv", type=Path, default=None, help="Input labels.csv path.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Output labels_verified.csv path.")
    parser.add_argument("--sample-size", type=int, default=50, help="Number of crops to sample for review.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling random seed.")
    parser.add_argument("--show", action="store_true", help="Display crop image window during review.")
    parser.add_argument("--auto-accept", action="store_true", help="Accept sampled labels without prompting.")
    parser.add_argument("--corrections-json", type=Path, default=None, help="Optional JSON map {crop_path: label}.")
    parser.add_argument("--no-sync-folders", action="store_true", help="Do not move crop files when relabeled.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for label review."""
    args = parse_args(argv)
    review_weak_labels(
        data_dir=args.data_dir,
        labels_csv=args.labels_csv,
        output_csv=args.output_csv,
        sample_size=args.sample_size,
        seed=args.seed,
        show_images=args.show,
        auto_accept=args.auto_accept,
        corrections_json=args.corrections_json,
        sync_folders=not args.no_sync_folders,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
