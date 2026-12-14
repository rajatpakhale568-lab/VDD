"""Fine-tune EfficientNet-B0 for vehicle damage severity classification.

Uses class-weighted CrossEntropyLoss, CosineAnnealingLR scheduler, mixed
precision (AMP), and early stopping on validation weighted F1. Saves the best
checkpoint to `ml/models/severity_best.pt`.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from ml.src.dataset.constants import ML_ROOT, PROJECT_ROOT
from ml.src.severity.dataset import build_dataloaders
from ml.src.severity.rules import DEFAULT_SEVERITY_CONFIG, load_severity_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_severity_model(
    num_classes: int = 3,
    pretrained: bool = True,
) -> nn.Module:
    """Build EfficientNet-B0 with a custom severity classification head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def _resolve_repo_path(path_val: str | Path) -> Path:
    p = Path(path_val)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    amp_enabled: bool = False,
) -> tuple[float, float, float]:
    """Run one train or validation epoch and return `(loss, accuracy, weighted_f1)`."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train and optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1).detach().cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.detach().cpu().tolist())

    n_samples = max(1, len(all_targets))
    avg_loss = total_loss / float(n_samples)
    acc = float(accuracy_score(all_targets, all_preds)) if all_targets else 0.0
    wf1 = float(f1_score(all_targets, all_preds, average="weighted", zero_division=0)) if all_targets else 0.0
    return avg_loss, acc, wf1


def train_severity_classifier(
    config: dict[str, Any],
    data_dir_override: Optional[Path] = None,
    weights_path_override: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    device_override: Optional[str] = None,
    reports_dir_override: Optional[Path] = None,
) -> Path:
    """Train EfficientNet-B0 severity classifier with AMP, class weights, and early stopping."""
    t_cfg = config["training"]
    classes = tuple(config["severity_classes"])
    seed = int(t_cfg["seed"])
    set_seed(seed)

    data_dir = data_dir_override or _resolve_repo_path(t_cfg["data_dir"])
    weights_path = weights_path_override or _resolve_repo_path(t_cfg["weights_path"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    img_size = int(t_cfg["img_size"])
    batch_size = int(t_cfg["batch_size"])
    epochs = int(t_cfg["epochs"])
    lr = float(t_cfg["lr"])
    weight_decay = float(t_cfg["weight_decay"])
    patience = int(t_cfg["patience"])
    num_workers = int(t_cfg["num_workers"])
    pretrained = bool(t_cfg["pretrained"])
    use_amp_cfg = bool(t_cfg["use_amp"])

    if device_override:
        device = torch.device(device_override)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp_cfg and device.type == "cuda")

    loaders, datasets, class_weights = build_dataloaders(
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        classes=classes,
        csv_path=csv_path,
        pin_memory=(device.type == "cuda"),
    )

    if len(datasets["train"]) == 0:
        raise ValueError(f"Training dataset is empty under {data_dir / 'train'}")
    val_loader = loaders["val"] if len(datasets["val"]) > 0 else loaders["train"]

    logger.info(
        "Training severity classifier | train=%d val=%d | device=%s amp=%s | class_weights=%s",
        len(datasets["train"]),
        len(datasets["val"]),
        device,
        amp_enabled,
        [round(float(w), 3) for w in class_weights],
    )

    model = build_severity_model(num_classes=len(classes), pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    best_f1 = -1.0
    best_loss = float("inf")
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, tr_f1 = _run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
            amp_enabled=amp_enabled,
        )
        val_loss, val_acc, val_f1 = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            amp_enabled=amp_enabled,
        )
        scheduler.step()

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 4),
                "train_f1": round(tr_f1, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_f1": round(val_f1, 4),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f train_f1=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f",
            epoch,
            epochs,
            tr_loss,
            tr_f1,
            val_loss,
            val_acc,
            val_f1,
        )

        improved = (val_f1 > best_f1) or (val_f1 == best_f1 and val_loss < best_loss)
        if improved:
            best_f1 = val_f1
            best_loss = val_loss
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": str(t_cfg["backbone"]),
                    "class_names": list(classes),
                    "img_size": img_size,
                    "val_f1": round(val_f1, 4),
                    "val_acc": round(val_acc, 4),
                    "epoch": epoch,
                },
                weights_path,
            )
            logger.info("Saved new best checkpoint -> %s (val_f1=%.4f)", weights_path, val_f1)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                break

    reports_dir = reports_dir_override or (ML_ROOT / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "severity_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    return weights_path


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for severity model training."""
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 severity classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_SEVERITY_CONFIG, help="Path to severity.yaml.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override severity data directory.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional labels_verified.csv path.")
    parser.add_argument("--weights-path", type=Path, default=None, help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--device", default=None, help="Device override (cuda, cpu).")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision (AMP).")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for training severity classifier."""
    args = parse_args(argv)
    cfg = copy.deepcopy(load_severity_config(args.config))
    t_cfg = cfg["training"]
    if args.epochs is not None:
        t_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        t_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        t_cfg["lr"] = args.lr
    if args.patience is not None:
        t_cfg["patience"] = args.patience
    if args.seed is not None:
        t_cfg["seed"] = args.seed
    if args.num_workers is not None:
        t_cfg["num_workers"] = args.num_workers
    if args.no_pretrained:
        t_cfg["pretrained"] = False
    if args.no_amp:
        t_cfg["use_amp"] = False

    train_severity_classifier(
        config=cfg,
        data_dir_override=args.data_dir,
        weights_path_override=args.weights_path,
        csv_path=args.csv,
        device_override=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
