"""
Compare predictions on 5 test satellite images.

Generates a side-by-side comparison grid:
  Original Image | Ground Truth | Model Prediction | Overlay

Also prints urban planning statistics for each image.
"""

import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from train import build_model, load_checkpoint
from predict import predict_single
from utils.analytics import compute_urban_stats, format_urban_report
from utils.visualize import mask_to_color, overlay_segmentation


def compare_test_images(
    test_dir: str = os.path.join(config.DATA_DIR, "test_images"),
    model_type: str = config.MODEL_TYPE,
    checkpoint: str = config.BEST_MODEL_PATH,
    output_path: str = os.path.join(config.OUTPUT_DIR, "comparison_results.png"),
):
    """Load 5 test images, predict, and create a comparison figure."""

    device = config.DEVICE
    print(f"\n{'='*60}")
    print(f"  Satellite Segmentation - 5-Image Comparison")
    print(f"  Model: {model_type.upper()}  |  Device: {device}")
    print(f"{'='*60}\n")

    # Load model
    model = build_model(model_type).to(device)
    if os.path.isfile(checkpoint):
        model, _, _, val_score = load_checkpoint(model, None, checkpoint, device)
        print(f"  Best validation mIoU: {val_score:.4f}\n")
    else:
        print(f"  [!] No checkpoint found at {checkpoint} - using untrained model.\n")

    # Find test images
    test_files = sorted([
        f for f in os.listdir(test_dir)
        if f.startswith("test_") and not f.endswith("_gt.png")
        and f.endswith(".png")
    ])[:5]

    if len(test_files) == 0:
        print("No test images found!")
        return

    print(f"  Found {len(test_files)} test images.\n")

    # Create comparison figure
    fig, axes = plt.subplots(len(test_files), 4, figsize=(20, 5 * len(test_files)))
    fig.suptitle(
        f"Satellite Segmentation Results — {model_type.upper()} Model",
        fontsize=18, fontweight="bold", y=0.98,
        color="white",
    )
    fig.patch.set_facecolor("#1a1a2e")

    column_titles = ["Original Image", "Ground Truth", "Model Prediction", "Overlay"]

    all_stats = []

    for i, fname in enumerate(test_files):
        img_path = os.path.join(test_dir, fname)
        gt_path = os.path.join(test_dir, fname.replace(".png", "_gt.png"))

        # Predict
        pred_mask, colored_pred, original = predict_single(model, img_path, device)

        # Resize original for display
        original_resized = cv2.resize(original, (config.IMAGE_SIZE, config.IMAGE_SIZE))

        # Ground truth
        if os.path.isfile(gt_path):
            gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            gt_mask = cv2.resize(gt_mask, (config.IMAGE_SIZE, config.IMAGE_SIZE),
                                 interpolation=cv2.INTER_NEAREST)
            colored_gt = mask_to_color(gt_mask)
        else:
            gt_mask = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.uint8)
            colored_gt = mask_to_color(gt_mask)

        # Overlay
        overlay_img = overlay_segmentation(original_resized, pred_mask)

        # Urban stats
        stats = compute_urban_stats(pred_mask)
        all_stats.append((fname, stats))

        # Plot
        images = [original_resized, colored_gt, colored_pred, overlay_img]
        for j, (img, title) in enumerate(zip(images, column_titles)):
            ax = axes[i, j] if len(test_files) > 1 else axes[j]
            ax.imshow(img)
            ax.set_facecolor("#1a1a2e")
            if i == 0:
                ax.set_title(title, fontsize=13, fontweight="bold", color="white", pad=10)
            ax.axis("off")

            # Add image label on leftmost column
            if j == 0:
                ax.text(-0.05, 0.5, f"Image {i+1}",
                        transform=ax.transAxes, fontsize=12,
                        fontweight="bold", color="#00bcd4",
                        va="center", ha="right", rotation=90)

    plt.tight_layout(rect=[0.02, 0.02, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [OK] Comparison saved -> {output_path}")

    # ── Print stats for each image ────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  URBAN PLANNING STATISTICS FOR EACH IMAGE")
    print(f"{'='*60}")

    for fname, stats in all_stats:
        print(f"\n  [{fname}]")
        print(f"    Building Density : {stats['building_density']*100:.2f}%")
        print(f"    Road Coverage    : {stats['road_coverage_pct']:.2f}%")
        print(f"    Water Area       : {stats['water_area']:.0f} px")
        print(f"    Vegetation       : {stats['vegetation_coverage_pct']:.2f}%")
        print(f"    Background       : {stats['background_pct']:.2f}%")

    # ── Summary comparison table ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"  {'Image':<12} {'Building%':>10} {'Road%':>10} {'Water%':>10} {'Vegetation%':>12} {'Background%':>12}")
    print(f"  {'-'*56}")
    for fname, stats in all_stats:
        print(f"  {fname:<12} {stats['building_density']*100:>9.2f}% {stats['road_coverage_pct']:>9.2f}% "
              f"{stats['water_area']/config.IMAGE_SIZE**2*100:>9.2f}% {stats['vegetation_coverage_pct']:>11.2f}% "
              f"{stats['background_pct']:>11.2f}%")
    print(f"{'='*60}\n")

    # ── Save individual comparison images too ─────────────────────────────
    individual_dir = os.path.join(config.OUTPUT_DIR, "individual_results")
    os.makedirs(individual_dir, exist_ok=True)

    for i, fname in enumerate(test_files):
        img_path = os.path.join(test_dir, fname)
        pred_mask, colored_pred, original = predict_single(model, img_path, device)
        original_resized = cv2.resize(original, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        overlay_img = overlay_segmentation(original_resized, pred_mask)

        stem = os.path.splitext(fname)[0]
        cv2.imwrite(
            os.path.join(individual_dir, f"{stem}_prediction.png"),
            cv2.cvtColor(colored_pred, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            os.path.join(individual_dir, f"{stem}_overlay.png"),
            cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR),
        )

    print(f"  [OK] Individual results saved -> {individual_dir}\n")


if __name__ == "__main__":
    compare_test_images()
