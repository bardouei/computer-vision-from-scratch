import numpy as np
import pytest
from road_defect_segmentation.overlay import render_overlay


def test_overlay_preserves_background():
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    result = render_overlay(frame, mask, alpha=1.0)
    assert result[0, 0].tolist() == [0, 0, 255]
    assert result[1, 1].tolist() == [0, 0, 0]


def test_invalid_alpha():
    with pytest.raises(ValueError):
        render_overlay(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2)), alpha=1.5)


def test_wrong_mask_dimensions_raise():
    with pytest.raises(ValueError, match="height and width"):
        render_overlay(np.zeros((2, 3, 3), dtype=np.uint8), np.zeros((3, 2), dtype=np.uint8))
