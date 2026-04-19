"""
Training Pipeline for Satellite Imagery Semantic Segmentation.

Features:
  • Full training + validation loop with tqdm progress bars
  • Loss selection (CrossEntropy / Dice / Combined)
  • Mixed-precision training (AMP)
  • Gradient clipping
  • Learning-rate scheduling (ReduceLROnPlateau)
  • Early stopping
  • Model checkpoint saving (best + last)
  • TensorBoard experiment logging
  • Checkpoint resume support
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from models.unet import UNet, AttentionUNet, UNetResNet34
from models.segnet import SegNet
from utils.dataset import create_dataloaders
from utils.metrics import compute_all_metrics, mean_dice, mean_iou


# ─────────────────────────────────────────────────────────────────────────────
#  Loss functions
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """Soft Dice loss for multi-class segmentation."""

    def __init__(self, smooth: float = 1.0, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.smooth = smooth
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        targets_oh = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = (probs * targets_oh).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_oh.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Weighted sum of CrossEntropy and Dice losses."""

    def __init__(
        self,
        ce_weight: float = config.CE_WEIGHT,
        dice_weight: float = config.DICE_WEIGHT,
        num_classes: int = config.NUM_CLASSES,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(num_classes=num_classes)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def get_loss_function(loss_type: str = config.LOSS_TYPE) -> nn.Module:
    """Factory for loss functions."""
    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss()
    elif loss_type == "dice":
        return DiceLoss()
    elif loss_type == "combined":
        return CombinedLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# ─────────────────────────────────────────────────────────────────────────────
#  Model factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(model_type: str = config.MODEL_TYPE, num_classes: int = config.NUM_CLASSES) -> nn.Module:
    """Instantiate the requested model architecture."""
    model_type = model_type.lower()
    if model_type == "unet":
        return UNet(in_channels=3, num_classes=num_classes)
    elif model_type == "segnet":
        return SegNet(in_channels=3, num_classes=num_classes)
    elif model_type == "attention_unet":
        return AttentionUNet(in_channels=3, num_classes=num_classes)
    elif model_type == "unet_resnet34":
        return UNetResNet34(num_classes=num_classes, pretrained=config.USE_PRETRAINED_ENCODER)
    elif model_type == "deeplabv3plus":
        from models.deeplabv3plus import DeepLabV3Plus
        return DeepLabV3Plus(num_classes=num_classes, pretrained=config.USE_PRETRAINED_ENCODER)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# ─────────────────────────────────────────────────────────────────────────────
#  Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_score: float,
    path: str,
) -> None:
    """Save model + optimizer state to disk."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_score": val_score,
    }, path)
    print(f"  [*] Checkpoint saved -> {path}")


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
    device: str = config.DEVICE,
) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], int, float]:
    """Load checkpoint, returning (model, optimizer, epoch, val_score)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    epoch = ckpt.get("epoch", 0)
    val_score = ckpt.get("val_score", 0.0)
    print(f"  [*] Checkpoint loaded <- {path}  (epoch {epoch}, val_score {val_score:.4f})")
    return model, optimizer, epoch, val_score


# ─────────────────────────────────────────────────────────────────────────────
#  Training & Validation loops
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    scaler: Optional[GradScaler],
    grad_clip: float = config.GRADIENT_CLIP_VALUE,
) -> Dict[str, float]:
    """Run one training epoch. Returns dict of metrics."""
    model.train()
    running_loss = 0.0
    all_preds, all_targets = [], []

    pbar = tqdm(loader, desc="  Train", leave=False, ncols=100)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with autocast(device_type=device.split(":")[0]):
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    epoch_loss = running_loss / len(loader.dataset)
    miou = mean_iou(all_preds, all_targets, config.NUM_CLASSES)
    mdice = mean_dice(all_preds, all_targets, config.NUM_CLASSES)

    return {"loss": epoch_loss, "miou": miou, "dice": mdice}


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Dict[str, float]:
    """Run validation. Returns dict of metrics."""
    model.eval()
    running_loss = 0.0
    all_preds, all_targets = [], []

    pbar = tqdm(loader, desc="  Val  ", leave=False, ncols=100)
    for images, masks in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(masks.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    epoch_loss = running_loss / len(loader.dataset)
    metrics = compute_all_metrics(all_preds, all_targets, config.NUM_CLASSES)
    metrics["loss"] = epoch_loss

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
#  Main training driver
# ─────────────────────────────────────────────────────────────────────────────

def train(
    model_type: str = config.MODEL_TYPE,
    epochs: int = config.EPOCHS,
    lr: float = config.LEARNING_RATE,
    batch_size: int = config.BATCH_SIZE,
    resume_path: Optional[str] = None,
) -> None:
    """Full training procedure with validation, checkpointing, and logging."""

    device = config.DEVICE
    print(f"\n{'='*60}")
    print(f"  Satellite Segmentation - Training")
    print(f"  Model : {model_type.upper()}")
    print(f"  Device: {device}")
    print(f"  Epochs: {epochs}  |  LR: {lr}  |  Batch: {batch_size}")
    print(f"{'='*60}\n")

    # Data
    loaders = create_dataloaders(batch_size=batch_size)
    print(f"  Train samples : {len(loaders['train'].dataset)}")
    print(f"  Val samples   : {len(loaders['val'].dataset)}")
    print(f"  Test samples  : {len(loaders['test'].dataset)}\n")

    # Model
    model = build_model(model_type).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {total_params:,}\n")

    # Optimizer & scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", patience=config.LR_SCHEDULER_PATIENCE,
        factor=config.LR_SCHEDULER_FACTOR
    )

    # Loss
    criterion = get_loss_function()

    # AMP
    scaler = GradScaler() if config.USE_AMP and device.startswith("cuda") else None

    # TensorBoard
    writer = SummaryWriter(log_dir=config.TENSORBOARD_LOG_DIR)

    # Resume
    start_epoch = 0
    best_val_score = 0.0
    if resume_path and os.path.isfile(resume_path):
        model, optimizer, start_epoch, best_val_score = load_checkpoint(
            model, optimizer, resume_path, device
        )

    # History
    history = {"train_loss": [], "val_loss": [],
               "train_iou": [], "val_iou": [],
               "train_dice": [], "val_dice": []}

    patience_counter = 0

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        print(f"Epoch [{epoch+1}/{epochs}]")

        # Train
        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, scaler
        )

        # Validate
        val_metrics = validate(model, loaders["val"], criterion, device)

        # Scheduler step
        scheduler.step(val_metrics["mean_iou"])

        # Logging
        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"  T-Loss: {train_metrics['loss']:.4f}  |  V-Loss: {val_metrics['loss']:.4f}")
        print(f"  T-mIoU: {train_metrics['miou']:.4f}  |  V-mIoU: {val_metrics['mean_iou']:.4f}")
        print(f"  T-Dice: {train_metrics['dice']:.4f}  |  V-Dice: {val_metrics['mean_dice']:.4f}")
        print(f"  PixAcc: {val_metrics['pixel_accuracy']:.4f}  |  LR: {current_lr:.6f}  |  {elapsed:.1f}s\n")

        # TensorBoard
        writer.add_scalars("Loss", {"train": train_metrics["loss"],
                                     "val": val_metrics["loss"]}, epoch + 1)
        writer.add_scalars("mIoU", {"train": train_metrics["miou"],
                                     "val": val_metrics["mean_iou"]}, epoch + 1)
        writer.add_scalars("Dice", {"train": train_metrics["dice"],
                                     "val": val_metrics["mean_dice"]}, epoch + 1)
        writer.add_scalar("LR", current_lr, epoch + 1)

        # History
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_iou"].append(train_metrics["miou"])
        history["val_iou"].append(val_metrics["mean_iou"])
        history["train_dice"].append(train_metrics["dice"])
        history["val_dice"].append(val_metrics["mean_dice"])

        # Checkpoint — best
        if val_metrics["mean_iou"] > best_val_score:
            best_val_score = val_metrics["mean_iou"]
            save_checkpoint(model, optimizer, epoch + 1, best_val_score,
                            config.BEST_MODEL_PATH)
            patience_counter = 0
        else:
            patience_counter += 1

        # Checkpoint — last
        save_checkpoint(model, optimizer, epoch + 1, val_metrics["mean_iou"],
                        config.LAST_MODEL_PATH)

        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n  [!] Early stopping triggered after {patience_counter} epochs without improvement.")
            break

    writer.close()

    # Post-training: save curves
    from utils.visualize import plot_training_curves, plot_iou_curves, plot_dice_curves
    plot_training_curves(history["train_loss"], history["val_loss"],
                         save_path=os.path.join(config.OUTPUT_DIR, "loss_curves.png"))
    plot_iou_curves(history["train_iou"], history["val_iou"],
                    save_path=os.path.join(config.OUTPUT_DIR, "iou_curves.png"))
    plot_dice_curves(history["train_dice"], history["val_dice"],
                     save_path=os.path.join(config.OUTPUT_DIR, "dice_curves.png"))

    print(f"\n{'='*60}")
    print(f"  Training complete.  Best Val mIoU: {best_val_score:.4f}")
    print(f"  Best model saved -> {config.BEST_MODEL_PATH}")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train satellite segmentation model")
    parser.add_argument("--model", type=str, default=config.MODEL_TYPE,
                        choices=["unet", "segnet", "attention_unet", "unet_resnet34", "deeplabv3plus"],
                        help="Model architecture")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    train(
        model_type=args.model,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        resume_path=args.resume,
    )
