"""
Visualization utilities for satellite segmentation results.

Functions:
  • display_image / display_mask / overlay_segmentation
  • plot_training_curves / plot_iou_curves
  • plot_confusion_matrix
  • mask_to_color
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────────────────────────────────────
#  Colour mapping
# ─────────────────────────────────────────────────────────────────────────────

def mask_to_color(mask: np.ndarray, color_map: dict = config.COLOR_MAP) -> np.ndarray:
    """Convert a class-index mask (H, W) → RGB colour image (H, W, 3)."""
    h, w = mask.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in color_map.items():
        rgb[mask == class_id] = color
    return rgb


# ─────────────────────────────────────────────────────────────────────────────
#  Display helpers
# ─────────────────────────────────────────────────────────────────────────────

def display_image(
    image: np.ndarray,
    title: str = "Satellite Image",
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
) -> None:
    """Show an RGB image."""
    show = ax is None
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.tight_layout()
        plt.show()


def display_mask(
    mask: np.ndarray,
    title: str = "Segmentation Mask",
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
) -> None:
    """Show a coloured segmentation mask."""
    colored = mask_to_color(mask) if mask.ndim == 2 else mask
    display_image(colored, title=title, ax=ax, save_path=save_path)


def overlay_segmentation(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    title: str = "Overlay",
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """Blend a coloured mask over the original image and optionally display."""
    colored_mask = mask_to_color(mask) if mask.ndim == 2 else mask
    # Resize mask if needed
    if colored_mask.shape[:2] != image.shape[:2]:
        import cv2
        colored_mask = cv2.resize(
            colored_mask, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    overlay = (image * (1 - alpha) + colored_mask * alpha).clip(0, 255).astype(np.uint8)
    if ax is not None or save_path is not None:
        display_image(overlay, title=title, ax=ax, save_path=save_path)
    return overlay


def display_sample(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """Side-by-side: Image | Ground Truth | Prediction | Overlay."""
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    display_image(image, title="Input Image", ax=axes[0])
    display_mask(gt_mask, title="Ground Truth", ax=axes[1])
    display_mask(pred_mask, title="Prediction", ax=axes[2])
    overlay_segmentation(image, pred_mask, title="Overlay", ax=axes[3])
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  Training curve plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
) -> None:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train Loss", linewidth=2, color="#2196F3")
    ax.plot(epochs, val_losses, label="Val Loss", linewidth=2, color="#FF5722")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_iou_curves(
    train_ious: List[float],
    val_ious: List[float],
    save_path: Optional[str] = None,
) -> None:
    """Plot IoU curves over epochs."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = range(1, len(train_ious) + 1)
    ax.plot(epochs, train_ious, label="Train mIoU", linewidth=2, color="#4CAF50")
    ax.plot(epochs, val_ious, label="Val mIoU", linewidth=2, color="#9C27B0")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean IoU")
    ax.set_title("Mean IoU Over Epochs", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_dice_curves(
    train_dices: List[float],
    val_dices: List[float],
    save_path: Optional[str] = None,
) -> None:
    """Plot Dice score curves over epochs."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = range(1, len(train_dices) + 1)
    ax.plot(epochs, train_dices, label="Train Dice", linewidth=2, color="#FF9800")
    ax.plot(epochs, val_dices, label="Val Dice", linewidth=2, color="#00BCD4")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Dice Score")
    ax.set_title("Mean Dice Score Over Epochs", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = config.CLASS_NAMES,
    save_path: Optional[str] = None,
) -> None:
    """Plot a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))
    # Normalize
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix (Normalized)", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")

    # Annotate cells
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                    fontsize=10)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def create_legend_image(
    color_map: dict = config.COLOR_MAP,
    class_names: List[str] = config.CLASS_NAMES,
    save_path: Optional[str] = None,
) -> None:
    """Create a colour-legend image mapping classes to colours."""
    fig, ax = plt.subplots(figsize=(4, 2))
    for idx, name in enumerate(class_names):
        color = np.array(color_map[idx]) / 255.0
        ax.barh(idx, 1, color=color, edgecolor="black")
        ax.text(0.5, idx, name, va="center", ha="center", fontsize=11,
                fontweight="bold", color="white" if sum(color_map[idx]) < 380 else "black")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, len(class_names) - 0.5)
    ax.axis("off")
    ax.set_title("Class Legend", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
