from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a CPU-friendly balanced YOLO dataset subset.")
    parser.add_argument("--source", type=Path, default=Path("ml/data/processed"))
    parser.add_argument("--output", type=Path, default=Path("ml/data/processed_subset"))
    parser.add_argument("--train-limit", type=int, default=1000)
    parser.add_argument("--val-limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def collect_subset(source_split: Path, limit: int, seed: int) -> list[tuple[Path, Path]]:
    random.seed(seed)
    images_dir = source_split / "images"
    labels_dir = source_split / "labels"
    by_class: dict[int, list[tuple[Path, Path]]] = defaultdict(list)
    unmatched: list[tuple[Path, Path]] = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        image_path = next((images_dir / f"{label_path.stem}{suffix}" for suffix in (".jpg", ".jpeg", ".png", ".webp") if (images_dir / f"{label_path.stem}{suffix}").is_file()), None)
        if image_path is None:
            continue
        ids = {int(line.split()[0]) for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()}
        if not ids:
            unmatched.append((image_path, label_path))
        for class_id in ids:
            by_class[class_id].append((image_path, label_path))

    selected: dict[tuple[Path, Path], None] = {}
    target_per_class = max(1, limit // max(1, len(by_class)))
    for class_id in range(6):
        items = list(by_class.get(class_id, []))
        random.shuffle(items)
        for item in items[:target_per_class]:
            selected[item] = None
            if len(selected) >= limit:
                break
        if len(selected) >= limit:
            break

    if len(selected) < limit:
        all_items = [(images_dir / f"{label.stem}{suffix}", label) for label in sorted(labels_dir.glob("*.txt")) for suffix in (".jpg", ".jpeg", ".png", ".webp") if (images_dir / f"{label.stem}{suffix}").is_file()]
        random.shuffle(all_items)
        for item in all_items:
            selected.setdefault(item, None)
            if len(selected) >= limit:
                break
    return list(selected)[:limit]


def write_subset(items: list[tuple[Path, Path]], output_split: Path) -> None:
    images_dir = output_split / "images"
    labels_dir = output_split / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for image_path, label_path in items:
        shutil.copy2(image_path, images_dir / image_path.name)
        shutil.copy2(label_path, labels_dir / label_path.name)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_items = collect_subset(args.source / "train", args.train_limit, args.seed)
    val_items = collect_subset(args.source / "val", args.val_limit, args.seed + 1)
    write_subset(train_items, args.output / "train")
    write_subset(val_items, args.output / "val")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "data.yaml").write_text(
        f"path: {args.output.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "nc: 6\n"
        "names:\n"
        "  0: scratch\n"
        "  1: dent\n"
        "  2: crack\n"
        "  3: glass_shatter\n"
        "  4: lamp_broken\n"
        "  5: tire_flat\n",
        encoding="utf-8",
    )
    print(f"train={len(train_items)} val={len(val_items)} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
