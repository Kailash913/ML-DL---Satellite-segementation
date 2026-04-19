"""
Urban Planning Analytics Module.

Analyses segmented masks to produce actionable urban planning statistics:
  1. Building Density
  2. Road Coverage
  3. Water Body Area
  4. Vegetation Coverage
  5. Urban Growth Comparison (between two time-stamped masks)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# Class indices (from config)
_BG = 0
_BUILDING = 1
_ROAD = 2
_WATER = 3
_VEGETATION = 4


def _class_ratio(mask: np.ndarray, class_id: int) -> float:
    """Fraction of pixels belonging to `class_id`."""
    total = mask.size
    if total == 0:
        return 0.0
    return float((mask == class_id).sum()) / total


# ─────────────────────────────────────────────────────────────────────────────
#  Individual metrics
# ─────────────────────────────────────────────────────────────────────────────

def building_density(mask: np.ndarray) -> float:
    """Fraction of the image covered by buildings.

    Formula: building_pixels / total_pixels
    """
    return _class_ratio(mask, _BUILDING)


def road_coverage(mask: np.ndarray) -> float:
    """Percentage of the image covered by roads."""
    return _class_ratio(mask, _ROAD) * 100.0


def water_body_area(mask: np.ndarray, pixel_area_m2: float = 1.0) -> float:
    """Total water region size in square-metre units.

    Parameters
    ----------
    pixel_area_m2 : float
        Area represented by a single pixel (depends on image resolution).
        Default = 1.0 (returns pixel count).
    """
    return float((mask == _WATER).sum()) * pixel_area_m2


def vegetation_coverage(mask: np.ndarray) -> float:
    """Percentage of the image covered by vegetation."""
    return _class_ratio(mask, _VEGETATION) * 100.0


# ─────────────────────────────────────────────────────────────────────────────
#  All-in-one report
# ─────────────────────────────────────────────────────────────────────────────

def compute_urban_stats(
    mask: np.ndarray,
    pixel_area_m2: float = 1.0,
) -> Dict[str, float]:
    """Return a dictionary of all urban planning statistics."""
    return {
        "building_density": building_density(mask),
        "road_coverage_pct": road_coverage(mask),
        "water_area": water_body_area(mask, pixel_area_m2),
        "vegetation_coverage_pct": vegetation_coverage(mask),
        "background_pct": _class_ratio(mask, _BG) * 100.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Urban Growth Comparison
# ─────────────────────────────────────────────────────────────────────────────

def urban_growth_comparison(
    mask_before: np.ndarray,
    mask_after: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Compare two segmented images and report per-class coverage changes.

    Parameters
    ----------
    mask_before : ndarray  — segmentation mask at time T₁
    mask_after  : ndarray  — segmentation mask at time T₂

    Returns
    -------
    dict with keys for each class containing 'before', 'after', 'change'
    values (all as percentages).
    """
    results: Dict[str, Dict[str, float]] = {}
    for class_id, class_name in enumerate(config.CLASS_NAMES):
        before_pct = _class_ratio(mask_before, class_id) * 100.0
        after_pct = _class_ratio(mask_after, class_id) * 100.0
        results[class_name] = {
            "before_pct": round(before_pct, 4),
            "after_pct": round(after_pct, 4),
            "change_pct": round(after_pct - before_pct, 4),
        }
    return results


def format_urban_report(stats: Dict[str, float]) -> str:
    """Pretty-print urban statistics as a human-readable report string."""
    lines = [
        "=" * 50,
        "     URBAN PLANNING ANALYTICS REPORT",
        "=" * 50,
        f"  Building Density     : {stats['building_density']:.4f}  ({stats['building_density']*100:.2f}%)",
        f"  Road Coverage        : {stats['road_coverage_pct']:.2f}%",
        f"  Water Body Area      : {stats['water_area']:.0f} units²",
        f"  Vegetation Coverage  : {stats['vegetation_coverage_pct']:.2f}%",
        f"  Background / Bare    : {stats['background_pct']:.2f}%",
        "=" * 50,
    ]
    return "\n".join(lines)
