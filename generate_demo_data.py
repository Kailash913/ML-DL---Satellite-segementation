"""
Demo Data Generator — Creates realistic synthetic satellite imagery
and masks for training the segmentation model.

Generates scenes with:
  • Buildings (rectangular structures with varying colors/sizes)
  • Roads (horizontal/vertical/diagonal lines)
  • Water bodies (irregular blobs)
  • Vegetation (patches & clusters of green)
  • Background (brown/tan bare land)

This lets you run the full pipeline without needing external datasets.
For production use, replace with real data from Kaggle/ISPRS/SpaceNet.
"""

import os
import sys
import random

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def generate_satellite_scene(
    size: int = 512,
    seed: int | None = None,
) -> tuple:
    """Generate one synthetic satellite image + mask pair.

    Returns (image [H,W,3] uint8 RGB, mask [H,W] uint8 class-indices).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    image = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)

    # ── 0. Background / bare land ─────────────────────────────────────────
    # Sandy/brown terrain with noise
    base_r = random.randint(160, 200)
    base_g = random.randint(140, 170)
    base_b = random.randint(100, 130)
    image[:, :] = [base_r, base_g, base_b]
    noise = np.random.randint(-20, 20, (size, size, 3), dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # mask stays 0 (background)

    # ── 4. Vegetation patches (drawn first, below roads/buildings) ────────
    num_veg = random.randint(5, 15)
    for _ in range(num_veg):
        cx = random.randint(0, size - 1)
        cy = random.randint(0, size - 1)
        axes_a = random.randint(20, 80)
        axes_b = random.randint(20, 80)
        angle = random.randint(0, 180)
        green_r = random.randint(20, 80)
        green_g = random.randint(100, 180)
        green_b = random.randint(20, 70)
        cv2.ellipse(image, (cx, cy), (axes_a, axes_b), angle, 0, 360,
                     (green_r, green_g, green_b), -1)
        cv2.ellipse(mask, (cx, cy), (axes_a, axes_b), angle, 0, 360, 4, -1)

    # Add small vegetation clusters (trees)
    num_trees = random.randint(15, 40)
    for _ in range(num_trees):
        tx = random.randint(0, size - 1)
        ty = random.randint(0, size - 1)
        tr = random.randint(4, 12)
        green_r = random.randint(30, 90)
        green_g = random.randint(110, 190)
        green_b = random.randint(20, 60)
        cv2.circle(image, (tx, ty), tr, (green_r, green_g, green_b), -1)
        cv2.circle(mask, (tx, ty), tr, 4, -1)

    # ── 3. Water bodies ───────────────────────────────────────────────────
    num_water = random.randint(1, 3)
    for _ in range(num_water):
        cx = random.randint(50, size - 50)
        cy = random.randint(50, size - 50)
        num_pts = random.randint(6, 12)
        angles = sorted(np.random.uniform(0, 2 * np.pi, num_pts))
        radii = np.random.uniform(25, 70, num_pts)
        pts = []
        for a, r in zip(angles, radii):
            px = int(cx + r * np.cos(a))
            py = int(cy + r * np.sin(a))
            pts.append([px, py])
        pts = np.array(pts, dtype=np.int32)
        water_b = random.randint(140, 220)
        water_g = random.randint(80, 150)
        water_r = random.randint(20, 80)
        cv2.fillPoly(image, [pts], (water_r, water_g, water_b))
        cv2.fillPoly(mask, [pts], 3)

    # ── 2. Roads ──────────────────────────────────────────────────────────
    num_roads = random.randint(2, 5)
    for _ in range(num_roads):
        direction = random.choice(["h", "v", "d"])
        thickness = random.randint(6, 14)
        gray = random.randint(90, 160)
        road_color = (gray, gray, gray)

        if direction == "h":
            y = random.randint(30, size - 30)
            cv2.line(image, (0, y), (size, y), road_color, thickness)
            cv2.line(mask, (0, y), (size, y), 2, thickness)
        elif direction == "v":
            x = random.randint(30, size - 30)
            cv2.line(image, (x, 0), (x, size), road_color, thickness)
            cv2.line(mask, (x, 0), (x, size), 2, thickness)
        else:
            x1 = random.randint(0, size // 3)
            y1 = random.randint(0, size // 3)
            x2 = random.randint(2 * size // 3, size)
            y2 = random.randint(2 * size // 3, size)
            cv2.line(image, (x1, y1), (x2, y2), road_color, thickness)
            cv2.line(mask, (x1, y1), (x2, y2), 2, thickness)

    # ── 1. Buildings ──────────────────────────────────────────────────────
    num_buildings = random.randint(8, 25)
    for _ in range(num_buildings):
        bx = random.randint(10, size - 60)
        by = random.randint(10, size - 60)
        bw = random.randint(15, 50)
        bh = random.randint(15, 50)

        # Building rooftop colors (varied)
        style = random.choice(["light", "dark", "colored"])
        if style == "light":
            br = random.randint(180, 240)
            bg = random.randint(170, 230)
            bb = random.randint(160, 220)
        elif style == "dark":
            br = random.randint(60, 120)
            bg = random.randint(50, 110)
            bb = random.randint(40, 100)
        else:
            br = random.randint(140, 220)
            bg = random.randint(80, 160)
            bb = random.randint(80, 160)

        cv2.rectangle(image, (bx, by), (bx + bw, by + bh), (br, bg, bb), -1)
        cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 1, -1)

        # Add shadow effect
        shadow_offset = random.randint(2, 5)
        shadow = np.array([
            [bx + bw, by],
            [bx + bw + shadow_offset, by + shadow_offset],
            [bx + bw + shadow_offset, by + bh + shadow_offset],
            [bx + shadow_offset, by + bh + shadow_offset],
            [bx, by + bh],
            [bx + bw, by + bh],
        ], dtype=np.int32)

    # Add realistic texture noise
    texture_noise = np.random.randint(-8, 8, (size, size, 3), dtype=np.int16)
    image = np.clip(image.astype(np.int16) + texture_noise, 0, 255).astype(np.uint8)

    return image, mask


def generate_dataset(
    num_train: int = 200,
    num_val: int = 40,
    num_test: int = 5,
    image_size: int = 512,
    output_dir: str = config.DATA_DIR,
) -> None:
    """Generate a full synthetic dataset for training + testing."""

    image_dir = os.path.join(output_dir, "images")
    mask_dir = os.path.join(output_dir, "masks")
    test_dir = os.path.join(output_dir, "test_images")

    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    total = num_train + num_val + num_test

    print(f"\n{'='*60}")
    print(f"  Generating Synthetic Satellite Dataset")
    print(f"  Train: {num_train}  |  Val: {num_val}  |  Test: {num_test}")
    print(f"  Image Size: {image_size}x{image_size}")
    print(f"{'='*60}\n")

    # Generate training + validation images
    for i in tqdm(range(num_train + num_val), desc="Generating train/val data"):
        img, msk = generate_satellite_scene(size=image_size, seed=i)
        fname = f"sat_{i:04d}.png"
        cv2.imwrite(os.path.join(image_dir, fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(mask_dir, fname), msk)

    # Generate test images (separate folder for comparison)
    print()
    for i in tqdm(range(num_test), desc="Generating test images"):
        seed = 10000 + i  # different seeds from training
        img, msk = generate_satellite_scene(size=image_size, seed=seed)
        fname = f"test_{i+1:02d}.png"
        cv2.imwrite(os.path.join(test_dir, fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        # Also save ground truth masks for comparison
        cv2.imwrite(os.path.join(test_dir, f"test_{i+1:02d}_gt.png"), msk)

    print(f"\n  ✅ Dataset generated successfully!")
    print(f"  📁 Training images: {image_dir} ({num_train + num_val} images)")
    print(f"  📁 Test images:     {test_dir} ({num_test} images)")
    print(f"  📁 Masks:           {mask_dir}\n")


if __name__ == "__main__":
    generate_dataset(
        num_train=200,
        num_val=40,
        num_test=5,
        image_size=512,
    )
