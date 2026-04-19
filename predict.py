"""
Prediction Pipeline for Satellite Imagery Semantic Segmentation.

Capabilities:
  • Load a trained model checkpoint
  • Run inference on a single image or a directory of images
  • Convert predictions to coloured masks
  • Save predicted outputs to disk
  • Print urban planning statistics for each predicted image
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import config
from train import build_model, load_checkpoint
from utils.analytics import compute_urban_stats, format_urban_report
from utils.visualize import mask_to_color, overlay_segmentation


def preprocess_image(
    image_path: str,
    image_size: int = config.IMAGE_SIZE,
) -> tuple:
    """Read and preprocess a single image for inference.

    Returns (tensor [1, C, H, W], original_image [H, W, 3] uint8).
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original = image.copy()

    resized = cv2.resize(image, (image_size, image_size))
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0)  # add batch dim
    return tensor, original


@torch.no_grad()
def predict_single(
    model: torch.nn.Module,
    image_path: str,
    device: str = config.DEVICE,
    image_size: int = config.IMAGE_SIZE,
) -> tuple:
    """Run prediction on a single image.

    Returns (pred_mask [H, W] uint8, colored_mask [H, W, 3] uint8, original_image).
    """
    model.eval()
    tensor, original = preprocess_image(image_path, image_size)
    tensor = tensor.to(device)

    logits = model(tensor)
    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    colored = mask_to_color(pred)
    return pred, colored, original


def save_prediction(
    pred_mask: np.ndarray,
    colored_mask: np.ndarray,
    original_image: np.ndarray,
    output_dir: str,
    filename: str,
) -> None:
    """Save predicted mask, coloured mask, and overlay to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(filename)[0]

    # Coloured mask
    color_path = os.path.join(output_dir, f"{stem}_pred_color.png")
    cv2.imwrite(color_path, cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR))

    # Overlay
    overlay = overlay_segmentation(
        cv2.resize(original_image, (colored_mask.shape[1], colored_mask.shape[0])),
        pred_mask,
    )
    overlay_path = os.path.join(output_dir, f"{stem}_overlay.png")
    cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Raw mask (class indices)
    mask_path = os.path.join(output_dir, f"{stem}_pred_mask.png")
    cv2.imwrite(mask_path, pred_mask)

    print(f"  ✓ Saved: {color_path}")


def predict_directory(
    model: torch.nn.Module,
    input_dir: str,
    output_dir: str = config.PREDICTION_DIR,
    device: str = config.DEVICE,
) -> None:
    """Run prediction on every image in a directory."""
    files = sorted(
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in config.IMAGE_EXTENSIONS
    )
    if not files:
        print(f"No images found in {input_dir}")
        return

    print(f"\nPredicting {len(files)} image(s) …\n")
    for fname in files:
        path = os.path.join(input_dir, fname)
        pred_mask, colored, original = predict_single(model, path, device)
        save_prediction(pred_mask, colored, original, output_dir, fname)

        # Urban stats
        stats = compute_urban_stats(pred_mask)
        print(format_urban_report(stats))
        print()


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Run segmentation prediction")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a single image")
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Directory of images to predict")
    parser.add_argument("--output_dir", type=str, default=config.PREDICTION_DIR)
    parser.add_argument("--model_type", type=str, default=config.MODEL_TYPE,
                        choices=["unet", "segnet", "attention_unet", "unet_resnet34", "deeplabv3plus"])
    parser.add_argument("--checkpoint", type=str, default=config.BEST_MODEL_PATH,
                        help="Path to model checkpoint (.pth)")
    args = parser.parse_args()

    device = config.DEVICE
    print(f"\nLoading model ({args.model_type}) on {device} …")
    model = build_model(args.model_type).to(device)

    if os.path.isfile(args.checkpoint):
        model, _, _, _ = load_checkpoint(model, None, args.checkpoint, device)
    else:
        print(f"  ⚠ Checkpoint not found: {args.checkpoint}  — using untrained model.")

    if args.image:
        pred_mask, colored, original = predict_single(model, args.image, device)
        save_prediction(pred_mask, colored, original, args.output_dir,
                        os.path.basename(args.image))
        stats = compute_urban_stats(pred_mask)
        print(format_urban_report(stats))
    elif args.input_dir:
        predict_directory(model, args.input_dir, args.output_dir, device)
    else:
        print("Please provide --image or --input_dir.")


if __name__ == "__main__":
    main()
