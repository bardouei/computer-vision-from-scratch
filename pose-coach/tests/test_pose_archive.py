"""Regression tests for structural checks on Pose Landmarker bundles."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from squat_coach import model


def write_bundle(path, entries):
    with ZipFile(path, "w") as bundle:
        for name, contents in entries.items():
            bundle.writestr(name, contents)


class PoseArchiveTests(unittest.TestCase):
    def test_explicit_incomplete_bundle_is_rejected_without_downloading(self):
        invalid = {
            "empty": {},
            "unrelated": {"readme.txt": b"not a pose model"},
            "missing_landmarks": {"pose_detector.tflite": b"detector"},
            "empty_landmarks": {
                "pose_detector.tflite": b"detector",
                "pose_landmarks_detector.tflite": b"",
            },
        }
        with TemporaryDirectory() as root, patch.object(model, "urlretrieve") as download:
            for case, entries in invalid.items():
                with self.subTest(case=case):
                    path = Path(root) / f"{case}.task"
                    write_bundle(path, entries)
                    with self.assertRaises(ValueError):
                        model.ensure_model(path)
            download.assert_not_called()

    def test_incomplete_download_leaves_previous_cache_untouched(self):
        def download(_url, destination):
            write_bundle(destination, {"pose_detector.tflite": b"detector"})

        with TemporaryDirectory() as root:
            cache = Path(root) / "cached.task"
            cache.write_bytes(b"previous invalid cache")
            with (
                patch.object(model, "BUNDLED_MODEL", Path(root) / "absent.task"),
                patch.object(model, "MODEL_PATH", cache),
                patch.object(model, "urlretrieve", side_effect=download) as fetch,
            ):
                with self.assertRaises(RuntimeError):
                    model.ensure_model()
                fetch.assert_called_once()
            self.assertEqual(cache.read_bytes(), b"previous invalid cache")
            self.assertEqual(list(Path(root).glob(".pose-*")), [])


if __name__ == "__main__":
    unittest.main()
