"""
Configuration module for Satellite Imagery Semantic Segmentation.

Centralizes all hyperparameters, paths, and settings for the training,
evaluation, and deployment pipelines.
"""

import os
import torch

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
MASK_DIR = os.path.join(DATA_DIR, "masks")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
PREDICTION_DIR = os.path.join(OUTPUT_DIR, "predictions")

# Create directories if they don't exist
for _dir in [DATA_DIR, IMAGE_DIR, MASK_DIR, OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR, PREDICTION_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Model Configuration
# ──────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE = 256
BATCH_SIZE = 8
NUM_CLASSES = 5
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

# Choices: "unet", "segnet", "attention_unet", "deeplabv3plus"
MODEL_TYPE = "unet"

# Whether to use a pretrained ResNet34 encoder (for U-Net variants)
USE_PRETRAINED_ENCODER = False

# ──────────────────────────────────────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────────────────────────────────────────────────────────
# Loss Function — "cross_entropy", "dice", "combined"
# ──────────────────────────────────────────────────────────────────────────────
LOSS_TYPE = "combined"
DICE_WEIGHT = 0.5          # weight of dice term in combined loss
CE_WEIGHT = 0.5            # weight of cross-entropy term in combined loss

# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Early stopping
EARLY_STOPPING_PATIENCE = 15

# Gradient clipping max norm
GRADIENT_CLIP_VALUE = 1.0

# Mixed precision training
USE_AMP = True

# DataLoader workers (set 0 on Windows if issues arise)
NUM_WORKERS = 0 if os.name == "nt" else 4

# Learning-rate scheduler
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5

# ──────────────────────────────────────────────────────────────────────────────
# Class Names & Colour Map (RGB)
# ──────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Background", "Building", "Road", "Water", "Vegetation"]

# Colour map used for visualization & prediction overlays
COLOR_MAP = {
    0: (0, 0, 0),         # Background → Black
    1: (255, 0, 0),       # Building   → Red
    2: (128, 128, 128),   # Road       → Gray
    3: (0, 0, 255),       # Water      → Blue
    4: (0, 255, 0),       # Vegetation → Green
}

# ──────────────────────────────────────────────────────────────────────────────
# Dataset — "potsdam", "deepglobe", "spacenet", "custom"
# ──────────────────────────────────────────────────────────────────────────────
DATASET_TYPE = "custom"

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# ──────────────────────────────────────────────────────────────────────────────
# TensorBoard
# ──────────────────────────────────────────────────────────────────────────────
TENSORBOARD_LOG_DIR = os.path.join(LOG_DIR, "tensorboard")
os.makedirs(TENSORBOARD_LOG_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint file name
# ──────────────────────────────────────────────────────────────────────────────
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")
