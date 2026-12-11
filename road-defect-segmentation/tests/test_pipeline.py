import json

import cv2
import numpy as np
import pytest

from road_defect_segmentation import __main__ as cli
from road_defect_segmentation.app import run_image, run_stream
from road_defect_segmentation.model import resolve_class


class FixtureSegmenter:
    label = "crack"

    def predict(self, frame, threshold=0.5):
        height, width = frame.shape[:2]
        mask = np.zeros((height, width), np.uint8)
        mask[90:100, 20:30] = 1
        return mask


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (360, 160))
    try:
        assert writer.isOpened(), "OpenCV needs an MP4 encoder for this regression test"
        for value in range(0, 100, 20):
            writer.write(np.full((160, 360, 3), value, np.uint8))
    finally:
        writer.release()
    return path


def test_headless_image_publishes_mask_overlay_and_json(tmp_path):
    source = tmp_path / "image.png"
    assert cv2.imwrite(str(source), np.zeros((160, 360, 3), np.uint8))
    output = tmp_path / "result"
    run_image(source, output, FixtureSegmenter())
    mask = cv2.imread(str(output / "image_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) == {0, 255}
    assert np.count_nonzero(mask) == 100
    stats = json.loads((output / "image_stats.json").read_text())
    assert stats == {"defect_pixels": 100, "coverage_percent": 0.17, "label": "crack"}
    assert (output / "image_overlay.png").is_file()


def test_headless_video_writes_every_frame_to_a_separate_file(video):
    output = video.with_name("output.mp4")
    original = video.read_bytes()
    run_stream(video, FixtureSegmenter(), output=output, display=False)
    assert video.read_bytes() == original
    capture = cv2.VideoCapture(str(output))
    decoded = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded.append(frame.shape)
    finally:
        capture.release()
    assert decoded == [(160, 360, 3)] * 5
    assert list(video.parent.glob(".road-*")) == []


@pytest.mark.parametrize("alias_type", ["same", "symlink", "hardlink"])
def test_rejects_video_output_alias(video, alias_type):
    output = video
    original = video.read_bytes()
    if alias_type == "hardlink":
        output = video.with_name("other.mp4")
        output.hardlink_to(video)
    if alias_type == "symlink":
        output = video.with_name("link.mp4")
        try:
            output.symlink_to(video)
        except OSError as error:
            pytest.skip(f"Symlinks unavailable: {error}")
    with pytest.raises(ValueError, match="different"):
        run_stream(video, FixtureSegmenter(), output=output, display=False)
    assert video.read_bytes() == original


def test_failed_inference_leaves_existing_output_intact(video):
    class FailingSegmenter(FixtureSegmenter):
        attempts = 0

        def predict(self, frame, threshold=0.5):
            self.attempts += 1
            if self.attempts == 2:
                raise RuntimeError("Fixture inference stopped")
            return super().predict(frame, threshold)

    output = video.with_name("output.mp4")
    output.write_bytes(b"previous output")
    with pytest.raises(RuntimeError, match="Fixture inference stopped"):
        run_stream(video, FailingSegmenter(), output=output, display=False)
    assert output.read_bytes() == b"previous output"
    assert list(video.parent.glob(".road-*")) == []


def test_cli_rejects_collision_before_loading_model(video, monkeypatch, capsys):
    from road_defect_segmentation import model

    def unexpected(**kwargs):
        pytest.fail("A rejected CLI invocation must not download or construct a model")

    monkeypatch.setattr(model, "RoadSegmenter", unexpected)
    assert cli.main(["--video", str(video), "--output", str(video), "--no-display"]) == 1
    assert "different" in capsys.readouterr().err


def test_model_label_resolution_uses_metadata():
    assert resolve_class({0: "unlabeled", 1: "crack", 2: "potholes"}, "POTHOLE") == 2
    assert resolve_class({"1": "cracks"}, "crack") == 1
    with pytest.raises(ValueError, match="Available labels"):
        resolve_class({0: "background", 1: "damage"}, "pothole")
    with pytest.raises(ValueError, match="Expected one"):
        resolve_class({0: "crack", 1: "cracks"}, "crack")
