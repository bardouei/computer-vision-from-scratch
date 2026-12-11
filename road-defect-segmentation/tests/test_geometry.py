import numpy as np
from road_defect_segmentation.geometry import filter_small_regions, summarize


def test_filter_small_regions():
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[0, 0] = 1
    mask[4:8, 4:8] = 1
    actual = filter_small_regions(mask, min_area=5)
    assert int(actual.sum()) == 16
    assert actual[0, 0] == 0


def test_coverage():
    mask = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    assert summarize(mask) == {"defect_pixels": 2, "coverage_percent": 50.0}


def test_empty():
    assert summarize(np.zeros((0, 0), dtype=np.uint8))["coverage_percent"] == 0.0
