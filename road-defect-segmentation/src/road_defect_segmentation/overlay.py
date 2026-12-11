"""Colorize segmentation masks and annotate counts."""
import cv2
import numpy as np


def render_overlay(frame: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    output = frame.copy()
    if mask.shape != frame.shape[:2]:
        raise ValueError("mask must match the frame height and width")
    active = mask.astype(bool)
    if active.any():
        color = np.array([0, 0, 255], dtype=np.float32)  # BGR red
        output[active] = np.clip(frame[active].astype(np.float32) * (1 - alpha) + color * alpha, 0, 255).astype(np.uint8)
    return output


def draw_info(frame: np.ndarray, coverage_percent: float, label: str = "pothole") -> np.ndarray:
    cv2.rectangle(frame, (10, 10), (330, 68), (20, 20, 20), -1)
    cv2.putText(frame, f"{label.capitalize()} coverage: {coverage_percent:.2f}%", (20, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame
