"""Shared constants and label mappings for the VDD dataset pipeline."""

from __future__ import annotations

from pathlib import Path

# Unified damage classes defined in PLAN.md Section 6
DAMAGE_CLASSES: tuple[str, ...] = (
    "scratch",
    "dent",
    "crack",
    "glass_shatter",
    "lamp_broken",
    "tire_flat",
)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(DAMAGE_CLASSES)}
ID_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(DAMAGE_CLASSES)}

# Supported image file extensions across dataset utilities
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Default synonym mapping from raw dataset labels (normalized lowercase) to unified classes.
# Datasets with custom labels can extend or override this via a JSON/YAML mapping file.
DEFAULT_SYNONYM_MAP: dict[str, str] = {
    # scratch
    "scratch": "scratch",
    "scratches": "scratch",
    "surface_scratch": "scratch",
    "paint_scratch": "scratch",
    "minor_scratch": "scratch",
    "scrape": "scratch",
    "scuff": "scratch",
    # dent
    "dent": "dent",
    "dents": "dent",
    "dented": "dent",
    "body_dent": "dent",
    "door_dent": "dent",
    "bumper_dent": "dent",
    "deformation": "dent",
    "crush": "dent",
    "crumple": "dent",
    # crack
    "crack": "crack",
    "cracks": "crack",
    "cracked": "crack",
    "bumper_crack": "crack",
    "paint_crack": "crack",
    "tear": "crack",
    # glass_shatter
    "glass_shatter": "glass_shatter",
    "glass_shattered": "glass_shatter",
    "shattered_glass": "glass_shatter",
    "broken_glass": "glass_shatter",
    "windshield_damage": "glass_shatter",
    "windshield_crack": "glass_shatter",
    "window_shatter": "glass_shatter",
    "broken_windshield": "glass_shatter",
    # lamp_broken
    "lamp_broken": "lamp_broken",
    "broken_lamp": "lamp_broken",
    "headlight_broken": "lamp_broken",
    "taillight_broken": "lamp_broken",
    "broken_light": "lamp_broken",
    "headlamp_broken": "lamp_broken",
    "light_broken": "lamp_broken",
    "broken_headlight": "lamp_broken",
    "broken_taillight": "lamp_broken",
    # tire_flat
    "tire_flat": "tire_flat",
    "flat_tire": "tire_flat",
    "flat_tyre": "tire_flat",
    "tyre_flat": "tire_flat",
    "puncture": "tire_flat",
    "damaged_tire": "tire_flat",
    "damaged_tyre": "tire_flat",
}

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
ML_ROOT: Path = PROJECT_ROOT / "ml"
RAW_DATA_DIR: Path = ML_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = ML_ROOT / "data" / "processed"
DATA_YAML_PATH: Path = ML_ROOT / "data" / "data.yaml"
