"""Mask postprocessing helpers."""
import cv2
import numpy as np


def filter_small_regions(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Remove disconnected components smaller than min_area pixels."""
    if min_area < 0:
        raise ValueError("min_area must be non-negative")
    binary = (mask > 0).astype(np.uint8)
    if min_area <= 1:
        return binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = np.zeros_like(binary)
    for idx in range(1, count):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            result[labels == idx] = 1
    return result


def summarize(mask: np.ndarray) -> dict:
    """Simple mask statistics: pixel area and affected image fraction."""
    pixels = int(np.count_nonzero(mask))
    total = int(mask.size)
    return {"defect_pixels": pixels, "coverage_percent": round(100 * pixels / total, 2) if total else 0.0}
