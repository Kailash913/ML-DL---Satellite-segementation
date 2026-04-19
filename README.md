# 🛰️ Satellite Imagery Semantic Segmentation for Urban Planning

A production-grade deep learning system for segmenting satellite/aerial images into multiple land-use classes to support urban planning decisions.

## Features

| Component | Details |
|-----------|---------|
| **Models** | U-Net, SegNet, Attention U-Net, U-Net + ResNet34 Encoder, DeepLabV3+ |
| **Classes** | Background, Building, Road, Water, Vegetation |
| **Framework** | PyTorch with mixed-precision (AMP) training |
| **Loss Functions** | CrossEntropy, Dice, Combined (configurable) |
| **Metrics** | Pixel Accuracy, mIoU, Dice, Precision, Recall, F1 |
| **Augmentations** | Albumentations: flip, rotate, brightness, contrast, crop, noise |
| **Deployment** | Streamlit web interface with statistical dashboards |
| **Logging** | TensorBoard for loss, IoU, Dice, and LR tracking |

---

## 📂 Project Structure

```
satellite_segmentation/
├── data/
│   ├── images/            # Satellite images
│   └── masks/             # Segmentation masks (class indices 0–4)
├── models/
│   ├── __init__.py
│   ├── unet.py            # U-Net, Attention U-Net, U-Net + ResNet34
│   ├── segnet.py          # SegNet with VGG-16 encoder
│   └── deeplabv3plus.py   # DeepLabV3+ (optional)
├── utils/
│   ├── __init__.py
│   ├── dataset.py         # Dataset class, augmentations, DataLoaders
│   ├── metrics.py         # All evaluation metrics
│   ├── visualize.py       # Plotting and visualization utilities
│   └── analytics.py       # Urban planning statistics
├── outputs/
│   ├── checkpoints/       # Saved model weights
│   ├── logs/              # TensorBoard logs
│   └── predictions/       # Prediction outputs
├── config.py              # All hyperparameters and settings
├── train.py               # Training pipeline
├── predict.py             # Inference pipeline
├── app.py                 # Streamlit deployment UI
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## 🚀 Installation

### 1. Clone / Download

```bash
cd satellite_segmentation
```

### 2. Create Virtual Environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **GPU Support:** Install the appropriate PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## 📁 Dataset Setup

### Mask Value Convention

| Class | Index | Colour |
|-------|-------|--------|
| Background / Bare Land | 0 | Black |
| Building | 1 | Red |
| Road | 2 | Gray |
| Water | 3 | Blue |
| Vegetation | 4 | Green |

### Directory Layout

Place your data in the following structure:

```
satellite_segmentation/
  data/
    images/
      img_001.png
      img_002.png
      ...
    masks/
      img_001.png   # grayscale, pixel values 0–4
      img_002.png
      ...
```

> The mask file **stem** must match the image file stem (e.g., `img_001.png` → `img_001.png`).

### Supported Datasets

- **ISPRS Potsdam:** Convert the labelled tiles to grayscale masks with class indices 0–4.
- **DeepGlobe Land Cover:** Remap class labels to the 5-class scheme.
- **SpaceNet:** Convert building footprint annotations to class-indexed masks.

Set `DATASET_TYPE` in `config.py` if you need dataset-specific preprocessing.

---

## 🏋️ Training

### Basic Training

```bash
python train.py
```

### CLI Options

```bash
python train.py --model unet --epochs 100 --lr 0.0001 --batch_size 8
```

| Flag | Default | Options |
|------|---------|---------|
| `--model` | `unet` | `unet`, `segnet`, `attention_unet`, `unet_resnet34`, `deeplabv3plus` |
| `--epochs` | `100` | Any integer |
| `--lr` | `0.0001` | Any float |
| `--batch_size` | `8` | Any integer |
| `--resume` | `None` | Path to checkpoint `.pth` to resume training |

### Resume Training

```bash
python train.py --resume outputs/checkpoints/last_model.pth
```

### Monitor with TensorBoard

```bash
tensorboard --logdir outputs/logs/tensorboard
```

---

## 🔍 Prediction

### Single Image

```bash
python predict.py --image path/to/satellite_image.png --model_type unet
```

### Batch Prediction

```bash
python predict.py --input_dir path/to/images/ --output_dir outputs/predictions/
```

### Output Files

For each input image, three files are saved:
- `<name>_pred_mask.png` — raw class-index mask
- `<name>_pred_color.png` — coloured segmentation mask
- `<name>_overlay.png` — blended overlay on the original image

---

## 🌐 Streamlit Deployment

```bash
streamlit run app.py
```

**UI Features:**
- Upload satellite image
- Select model architecture
- View segmentation mask + overlay
- Interactive urban planning statistics
- Download results
- Temporal comparison (upload two images)

---

## ⚡ Performance Tuning

### Mixed Precision (AMP)
Enabled by default on CUDA. Set `USE_AMP = True` in `config.py`.

### Gradient Clipping
Set `GRADIENT_CLIP_VALUE` in `config.py` (default: 1.0).

### DataLoader Workers
Adjust `NUM_WORKERS` in `config.py` (auto-set to 0 on Windows).

### Pretrained Encoder
Set `USE_PRETRAINED_ENCODER = True` and use `--model unet_resnet34` for transfer learning.

### Batch Size
Reduce `BATCH_SIZE` if running out of GPU memory.

### Learning Rate Schedule
`ReduceLROnPlateau` is applied automatically. Tune `LR_SCHEDULER_PATIENCE` and `LR_SCHEDULER_FACTOR`.

---

## 📊 Metrics Reference

| Metric | Formula |
|--------|---------|
| **Pixel Accuracy** | correct_pixels / total_pixels |
| **IoU (per-class)** | TP / (TP + FP + FN) |
| **Mean IoU** | average of per-class IoU |
| **Dice Score** | 2 × TP / (2 × TP + FP + FN) |
| **Precision** | TP / (TP + FP) |
| **Recall** | TP / (TP + FN) |
| **F1 Score** | 2 × Precision × Recall / (Precision + Recall) |

---

## 🏙️ Urban Planning Analytics

The `analytics.py` module provides:

1. **Building Density:** building_pixels / total_pixels
2. **Road Coverage:** percentage of road pixels
3. **Water Body Area:** total water region size
4. **Vegetation Coverage:** percentage of vegetation pixels
5. **Urban Growth Comparison:** diff between two time-stamped segmentation masks

---

## 📋 Configuration Reference

All settings are centralized in `config.py`:

```python
IMAGE_SIZE       = 256
BATCH_SIZE       = 8
NUM_CLASSES      = 5
EPOCHS           = 100
LEARNING_RATE    = 0.0001
MODEL_TYPE       = "unet"       # unet | segnet | attention_unet | unet_resnet34 | deeplabv3plus
DEVICE           = "cuda"       # auto-detected
LOSS_TYPE        = "combined"   # cross_entropy | dice | combined
USE_AMP          = True
EARLY_STOPPING_PATIENCE = 15
```

---

## 🔧 Requirements

- Python 3.9+
- PyTorch 2.0+
- See `requirements.txt` for full list.

---

## License

This project is provided for educational and research purposes.
