"""
PyTorch Dataset for satellite image segmentation.

Supports:
  • ISPRS Potsdam
  • DeepGlobe Land Cover
  • SpaceNet
  • Any custom dataset following the data/images + data/masks convention

Handles missing masks gracefully by generating blank (all-background) masks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────────────────────────────────────
#  Augmentation pipelines
# ─────────────────────────────────────────────────────────────────────────────

def get_train_augmentation(image_size: int = config.IMAGE_SIZE) -> A.Compose:
    """Training augmentation pipeline with spatial + pixel-level transforms."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=30, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2,
                                   contrast_limit=0.2, p=0.5),
        A.RandomCrop(height=image_size, width=image_size, p=0.3),
        A.Resize(image_size, image_size),  # ensure size after crop
        A.GaussNoise(p=0.3),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),  # 0-255 → 0-1
        ToTensorV2(),
    ])


def get_val_augmentation(image_size: int = config.IMAGE_SIZE) -> A.Compose:
    """Validation / test augmentation: resize + normalize only."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class SatelliteDataset(Dataset):
    """
    Loads image–mask pairs for multi-class segmentation.

    Parameters
    ----------
    image_paths : list of str
        Absolute paths to satellite images.
    mask_paths : list of str
        Absolute paths to corresponding label masks.
    transform : albumentations.Compose or None
        Augmentation pipeline.
    num_classes : int
        Number of segmentation classes; used for one-hot encoding.
    """

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        transform: Optional[A.Compose] = None,
        num_classes: int = config.NUM_CLASSES,
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.num_classes = num_classes

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Read image (BGR → RGB)
        image = cv2.imread(self.image_paths[idx])
        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {self.image_paths[idx]}"
            )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read mask – handle missing files gracefully
        mask_path = self.mask_paths[idx]
        if mask_path and os.path.isfile(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros(
                    (image.shape[0], image.shape[1]), dtype=np.uint8
                )
        else:
            mask = np.zeros(
                (image.shape[0], image.shape[1]), dtype=np.uint8
            )

        # Clip mask values to valid class range
        mask = np.clip(mask, 0, self.num_classes - 1)

        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]   # Tensor C×H×W, float32
            mask = augmented["mask"]     # Tensor H×W, uint8 / long
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask)

        mask = mask.long()
        return image, mask


# ─────────────────────────────────────────────────────────────────────────────
#  Utility: discover image–mask pairs
# ─────────────────────────────────────────────────────────────────────────────

def discover_pairs(
    image_dir: str = config.IMAGE_DIR,
    mask_dir: str = config.MASK_DIR,
) -> Tuple[List[str], List[str]]:
    """Return sorted lists of (image_path, mask_path) pairs.

    Matches by filename stem. If a mask file is missing for an image,
    the mask path is set to empty string (handled in the Dataset).
    """
    image_files = sorted(
        f for f in os.listdir(image_dir)
        if Path(f).suffix.lower() in config.IMAGE_EXTENSIONS
    )

    image_paths: List[str] = []
    mask_paths: List[str] = []

    for fname in image_files:
        stem = Path(fname).stem
        img_path = os.path.join(image_dir, fname)
        # Try common mask extensions
        mask_path = ""
        for ext in config.IMAGE_EXTENSIONS:
            candidate = os.path.join(mask_dir, stem + ext)
            if os.path.isfile(candidate):
                mask_path = candidate
                break
        image_paths.append(img_path)
        mask_paths.append(mask_path)

    return image_paths, mask_paths


# ─────────────────────────────────────────────────────────────────────────────
#  Split & DataLoader helpers
# ─────────────────────────────────────────────────────────────────────────────

def split_dataset(
    image_paths: List[str],
    mask_paths: List[str],
    train_ratio: float = config.TRAIN_SPLIT,
    val_ratio: float = config.VAL_SPLIT,
    seed: int = 42,
) -> dict:
    """Split image–mask paths into train / val / test sets.

    Returns dict with keys ``train``, ``val``, ``test``;
    each value is a tuple ``(image_paths, mask_paths)``.
    """
    total = len(image_paths)
    assert total > 0, "No images found. Check your data directory."

    train_imgs, temp_imgs, train_masks, temp_masks = train_test_split(
        image_paths, mask_paths, train_size=train_ratio, random_state=seed
    )

    relative_val = val_ratio / (val_ratio + (1.0 - train_ratio - val_ratio))
    val_imgs, test_imgs, val_masks, test_masks = train_test_split(
        temp_imgs, temp_masks, train_size=relative_val, random_state=seed
    )

    return {
        "train": (train_imgs, train_masks),
        "val": (val_imgs, val_masks),
        "test": (test_imgs, test_masks),
    }


def create_dataloaders(
    image_dir: str = config.IMAGE_DIR,
    mask_dir: str = config.MASK_DIR,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    image_size: int = config.IMAGE_SIZE,
) -> dict:
    """Build train / val / test DataLoaders.

    Returns dict with keys ``train``, ``val``, ``test``, each a DataLoader.
    """
    image_paths, mask_paths = discover_pairs(image_dir, mask_dir)
    splits = split_dataset(image_paths, mask_paths)

    loaders = {}
    for split_name, (imgs, masks) in splits.items():
        transform = (
            get_train_augmentation(image_size)
            if split_name == "train"
            else get_val_augmentation(image_size)
        )
        ds = SatelliteDataset(imgs, masks, transform=transform)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split_name == "train"),
        )

    return loaders


def one_hot_encode(mask: torch.Tensor, num_classes: int = config.NUM_CLASSES) -> torch.Tensor:
    """Convert class-index mask (B, H, W) → one-hot (B, C, H, W)."""
    return (
        torch.nn.functional.one_hot(mask, num_classes)
        .permute(0, 3, 1, 2)
        .float()
    )
