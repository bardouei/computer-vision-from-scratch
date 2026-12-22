from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from squat_coach import model


def archive(path):
    with ZipFile(path, "w") as file:
        file.writestr("pose_detector.tflite", b"detector")
        file.writestr("pose_landmarks_detector.tflite", b"landmarks")
        file.writestr("metadata.txt", b"optional entry")


class ModelTests(unittest.TestCase):
    def test_explicit_missing_path_is_never_downloaded(self):
        with TemporaryDirectory() as root, patch.object(model, "urlretrieve") as download:
            path = Path(root) / "my-model.task"
            with self.assertRaises(ValueError):
                model.ensure_model(path)
            download.assert_not_called()
            self.assertFalse(path.exists())

    def test_explicit_malformed_archive_is_never_downloaded(self):
        with TemporaryDirectory() as root, patch.object(model, "urlretrieve") as download:
            path = Path(root) / "model.task"
            archive(path)
            bundle = path.read_bytes()
            for case, contents in {
                "truncated": bundle[:-1],
                "broken_local_header": b"BAD!" + bundle[4:],
            }.items():
                with self.subTest(case=case):
                    path.write_bytes(contents)
                    with self.assertRaises(ValueError):
                        model.ensure_model(path)
            download.assert_not_called()

    def test_checkout_prefers_bundled_model(self):
        with TemporaryDirectory() as root, patch.object(model, "urlretrieve") as download:
            bundled = Path(root) / "bundled.task"
            archive(bundled)
            with patch.object(model, "BUNDLED_MODEL", bundled):
                self.assertEqual(model.ensure_model(), bundled)
            download.assert_not_called()

    def test_invalid_bundled_archive_falls_back_to_valid_cache(self):
        with TemporaryDirectory() as root:
            bundled = Path(root) / "bundled.task"
            cache = Path(root) / "cache.task"
            with ZipFile(bundled, "w") as file:
                file.writestr("readme.txt", b"unrelated")
            archive(cache)
            with (
                patch.object(model, "BUNDLED_MODEL", bundled),
                patch.object(model, "MODEL_PATH", cache),
                patch.object(model, "urlretrieve") as download,
            ):
                self.assertEqual(model.ensure_model(), cache)
            download.assert_not_called()

    def test_download_recovers_from_incomplete_cache_and_reuses_archive(self):
        with TemporaryDirectory() as root:
            cache = Path(root) / "cache.task"
            with ZipFile(cache, "w") as file:
                file.writestr("pose_detector.tflite", b"detector")
            with patch.object(model, "BUNDLED_MODEL", Path(root) / "missing.task"), \
                    patch.object(model, "MODEL_PATH", cache), \
                    patch.object(model, "urlretrieve", side_effect=lambda _, path: archive(path)) as download:
                self.assertEqual(model.ensure_model(), cache)
                self.assertEqual(model.ensure_model(), cache)
                download.assert_called_once()
                self.assertEqual(list(Path(root).glob(".pose-*")), [])

    def test_rejected_download_leaves_no_partial_model(self):
        with TemporaryDirectory() as root:
            cache = Path(root) / "cache.task"
            with patch.object(model, "BUNDLED_MODEL", Path(root) / "missing.task"), \
                    patch.object(model, "MODEL_PATH", cache), \
                    patch.object(model, "urlretrieve", side_effect=lambda _, path: path.write_bytes(b"broken")):
                with self.assertRaises(RuntimeError):
                    model.ensure_model()
            self.assertFalse(cache.exists())
            self.assertEqual(list(Path(root).glob(".pose-*")), [])

    def test_interrupted_download_keeps_previous_cache(self):
        def interrupt(_url, pending):
            pending.write_bytes(b"partial download")
            raise OSError("connection lost")

        with TemporaryDirectory() as root:
            cache = Path(root) / "cache.task"
            cache.write_bytes(b"previous cache")
            with (
                patch.object(model, "BUNDLED_MODEL", Path(root) / "missing.task"),
                patch.object(model, "MODEL_PATH", cache),
                patch.object(model, "urlretrieve", side_effect=interrupt),
            ):
                with self.assertRaises(RuntimeError):
                    model.ensure_model()
            self.assertEqual(cache.read_bytes(), b"previous cache")
            self.assertEqual(list(Path(root).glob(".pose-*")), [])
