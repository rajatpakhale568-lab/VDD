"""PyTorch Dataset and DataLoader utilities for damage severity classification."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.src.dataset.constants import IMAGE_EXTENSIONS

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
SEVERITY_CLASSES: tuple[str, ...] = ("minor", "moderate", "severe")


def build_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Create torchvision image transforms for training or evaluation."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.80, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
                transforms.RandomRotation(degrees=12),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SeverityCropDataset(Dataset):
    """Dataset of cropped vehicle damage images labeled as `minor`, `moderate`, or `severe`."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        classes: tuple[str, ...] = SEVERITY_CLASSES,
        transform: Optional[transforms.Compose] = None,
        csv_path: Optional[Path] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.classes = tuple(classes)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        if csv_path is not None and csv_path.is_file():
            self._load_from_csv(csv_path)
        else:
            self._load_from_folders()

        self.targets: list[int] = [label_idx for _, label_idx in self.samples]

    def _load_from_folders(self) -> None:
        split_dir = self.data_dir / self.split
        for cls_name in self.classes:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            cls_idx = self.class_to_idx[cls_name]
            for path in sorted(cls_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((path, cls_idx))

    def _load_from_csv(self, csv_path: Path) -> None:
        df = pd.read_csv(csv_path)
        subset = df[df["split"] == self.split]
        for _, row in subset.iterrows():
            cls_name = str(row["severity_label"])
            if cls_name not in self.class_to_idx:
                continue
            img_path = self.data_dir / str(row["crop_path"])
            if img_path.is_file():
                self.samples.append((img_path, self.class_to_idx[cls_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label_idx = self.samples[index]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, label_idx


def compute_severity_class_weights(
    targets: list[int],
    num_classes: int = len(SEVERITY_CLASSES),
) -> torch.Tensor:
    """Compute inverse-frequency class weights normalized around 1.0."""
    counts = Counter(targets)
    present = [counts[i] for i in range(num_classes) if counts[i] > 0]
    if not present:
        return torch.ones(num_classes, dtype=torch.float32)

    total = float(sum(present))
    n_present = float(len(present))
    weights = [
        (total / (n_present * counts[i])) if counts[i] > 0 else 1.0
        for i in range(num_classes)
    ]
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor / tensor.mean().clamp(min=1e-6)


def build_dataloaders(
    data_dir: Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    classes: tuple[str, ...] = SEVERITY_CLASSES,
    csv_path: Optional[Path] = None,
    pin_memory: bool = False,
) -> tuple[dict[str, DataLoader], dict[str, SeverityCropDataset], torch.Tensor]:
    """Build `train`, `val`, and `test` DataLoaders and training class weights."""
    datasets: dict[str, SeverityCropDataset] = {}
    loaders: dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = SeverityCropDataset(
            data_dir=data_dir,
            split=split,
            classes=classes,
            transform=build_transforms(img_size=img_size, is_train=is_train),
            csv_path=csv_path,
        )
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    class_weights = compute_severity_class_weights(
        datasets["train"].targets,
        num_classes=len(classes),
    )
    return loaders, datasets, class_weights
