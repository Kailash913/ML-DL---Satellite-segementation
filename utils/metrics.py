"""
Evaluation metrics for semantic segmentation.

Provides:
  • Pixel Accuracy
  • Mean Intersection-over-Union (mIoU)
  • Per-class IoU
  • Dice Score (F1)
  • Precision, Recall, F1 Score (per-class and macro)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Safely move tensor to CPU and convert to numpy."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


# ─────────────────────────────────────────────────────────────────────────────
#  Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def compute_confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    """Compute a (num_classes × num_classes) confusion matrix.

    Parameters
    ----------
    preds : Tensor (B, H, W) — predicted class indices
    targets : Tensor (B, H, W) — ground-truth class indices
    """
    preds_np = _to_numpy(preds).flatten()
    targets_np = _to_numpy(targets).flatten()

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets_np, preds_np):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1
    return cm


# ─────────────────────────────────────────────────────────────────────────────
#  Pixel Accuracy
# ─────────────────────────────────────────────────────────────────────────────

def pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Overall pixel-level accuracy."""
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  IoU (Jaccard)
# ─────────────────────────────────────────────────────────────────────────────

def iou_per_class(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    """Per-class IoU array of shape (num_classes,)."""
    ious = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        pred_c = (preds == c)
        target_c = (targets == c)
        intersection = (pred_c & target_c).sum().item()
        union = (pred_c | target_c).sum().item()
        ious[c] = intersection / union if union > 0 else 0.0
    return ious


def mean_iou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> float:
    """Mean IoU across all classes."""
    return float(iou_per_class(preds, targets, num_classes).mean())


# ─────────────────────────────────────────────────────────────────────────────
#  Dice Score
# ─────────────────────────────────────────────────────────────────────────────

def dice_per_class(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    smooth: float = 1e-6,
) -> np.ndarray:
    """Per-class Dice coefficient."""
    scores = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        pred_c = (preds == c).float()
        target_c = (targets == c).float()
        intersection = (pred_c * target_c).sum().item()
        scores[c] = (2 * intersection + smooth) / (
            pred_c.sum().item() + target_c.sum().item() + smooth
        )
    return scores


def mean_dice(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> float:
    """Mean Dice score across all classes."""
    return float(dice_per_class(preds, targets, num_classes).mean())


# ─────────────────────────────────────────────────────────────────────────────
#  Precision / Recall / F1
# ─────────────────────────────────────────────────────────────────────────────

def precision_recall_f1(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    smooth: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Compute per-class precision, recall, and F1 score.

    Returns dict with keys ``precision``, ``recall``, ``f1``,
    each an ndarray of shape (num_classes,).
    """
    precision = np.zeros(num_classes, dtype=np.float64)
    recall = np.zeros(num_classes, dtype=np.float64)
    f1 = np.zeros(num_classes, dtype=np.float64)

    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()

        precision[c] = (tp + smooth) / (tp + fp + smooth)
        recall[c] = (tp + smooth) / (tp + fn + smooth)
        f1[c] = (2 * precision[c] * recall[c] + smooth) / (
            precision[c] + recall[c] + smooth
        )

    return {"precision": precision, "recall": recall, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
#  All-in-one summary
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> Dict[str, float]:
    """Return a flat dictionary of all scalar metrics."""
    prf = precision_recall_f1(preds, targets, num_classes)
    return {
        "pixel_accuracy": pixel_accuracy(preds, targets),
        "mean_iou": mean_iou(preds, targets, num_classes),
        "mean_dice": mean_dice(preds, targets, num_classes),
        "macro_precision": float(prf["precision"].mean()),
        "macro_recall": float(prf["recall"].mean()),
        "macro_f1": float(prf["f1"].mean()),
    }
