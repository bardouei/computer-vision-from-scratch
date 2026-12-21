import json
from pathlib import Path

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


@pytest.fixture
def image(tmp_path):
    source = tmp_path / "image.png"
    assert cv2.imwrite(str(source), np.zeros((160, 360, 3), np.uint8))
    return source


def test_headless_image_publishes_mask_overlay_and_json(tmp_path, image):
    output = tmp_path / "result"
    run_image(image, output, FixtureSegmenter())
    mask = cv2.imread(str(output / "image_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) == {0, 255}
    assert np.count_nonzero(mask) == 100
    stats = json.loads((output / "image_stats.json").read_text())
    assert stats == {"defect_pixels": 100, "coverage_percent": 0.17, "label": "crack"}
    assert (output / "image_overlay.png").is_file()


def test_image_rejects_directory_at_mask_path_without_replacing_overlay(tmp_path, image):
    output = tmp_path / "result"
    (output / "image_mask.png").mkdir(parents=True)
    overlay = output / "image_overlay.png"
    overlay.write_bytes(b"previous overlay")

    with pytest.raises(OSError, match="image_mask.png"):
        run_image(image, output, FixtureSegmenter())

    assert overlay.read_bytes() == b"previous overlay"
    assert (output / "image_mask.png").is_dir()
    assert not (output / "image_stats.json").exists()
    assert not list(output.glob(".road-*"))


@pytest.mark.parametrize("existing", [True, False])
def test_image_rolls_back_if_report_cannot_be_published(tmp_path, image, monkeypatch, existing):
    output = tmp_path / "result"
    output.mkdir()
    previous = {}
    if existing:
        for suffix in ("overlay.png", "mask.png", "stats.json"):
            path = output / f"image_{suffix}"
            previous[path] = f"old {suffix}".encode()
            path.write_bytes(previous[path])

    replace = Path.replace

    def fail_report(path, target):
        if target == output / "image_stats.json":
            raise PermissionError("Cannot replace report")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_report)
    with pytest.raises(PermissionError, match="Cannot replace report"):
        run_image(image, output, FixtureSegmenter())

    assert set(output.iterdir()) == set(previous)
    for path, contents in previous.items():
        assert path.read_bytes() == contents


def test_image_preserves_backup_if_rollback_also_fails(tmp_path, image, monkeypatch):
    output = tmp_path / "result"
    output.mkdir()
    overlay = output / "image_overlay.png"
    mask = output / "image_mask.png"
    overlay.write_bytes(b"old overlay")
    mask.write_bytes(b"old mask")
    replace = Path.replace

    def fail_report_and_mask_restore(path, target):
        if target == output / "image_stats.json":
            raise PermissionError("Cannot replace report")
        if target == mask and path.read_bytes() == b"old mask":
            raise PermissionError("Cannot restore mask")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_report_and_mask_restore)
    with pytest.raises(RuntimeError, match="Cannot restore mask") as error:
        run_image(image, output, FixtureSegmenter())

    assert overlay.read_bytes() == b"old overlay"
    backup, = output.glob(".road-backup-*")
    assert str(backup) in str(error.value)
    assert (backup / mask.name).read_bytes() == b"old mask"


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


def test_cli_rejects_invalid_image_output_before_loading_model(tmp_path, image, monkeypatch, capsys):
    from road_defect_segmentation import model

    output = tmp_path / "result"
    mask = output / "image_mask.png"
    mask.mkdir(parents=True)
    overlay = output / "image_overlay.png"
    stats = output / "image_stats.json"
    overlay.write_bytes(b"previous overlay")
    stats.write_bytes(b'{"label": "previous"}\n')

    def unexpected(**kwargs):
        pytest.fail("A rejected CLI invocation must not download or construct a model")

    monkeypatch.setattr(model, "RoadSegmenter", unexpected)
    assert cli.main(["--image", str(image), "--output", str(output)]) == 1
    assert "image_mask.png" in capsys.readouterr().err
    assert overlay.read_bytes() == b"previous overlay"
    assert stats.read_bytes() == b'{"label": "previous"}\n'
    assert mask.is_dir()


def test_model_label_resolution_uses_metadata():
    assert resolve_class({0: "unlabeled", 1: "crack", 2: "potholes"}, "POTHOLE") == 2
    assert resolve_class({"1": "cracks"}, "crack") == 1
    with pytest.raises(ValueError, match="Available labels"):
        resolve_class({0: "background", 1: "damage"}, "pothole")
    with pytest.raises(ValueError, match="Expected one"):
        resolve_class({0: "crack", 1: "cracks"}, "crack")
