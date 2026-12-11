from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import app


class FaceAppTests(unittest.TestCase):
    def write_blank(self, root):
        source = Path(root) / "input.png"
        self.assertTrue(cv2.imwrite(str(source), np.zeros((160, 180, 3), np.uint8)))
        return source

    def test_image_is_annotated_without_modifying_the_input(self):
        detector = Mock()
        detector.detect.return_value = [SimpleNamespace(
            bbox=[20, 30, 110, 130],
            confidence=0.9,
            landmarks=[[38, 65], [65, 65], [51, 82], [39, 95], [66, 95]],
        )]
        with TemporaryDirectory() as root:
            source = self.write_blank(root)
            output = app.image_output_path(source, None)
            self.assertEqual(app.run_image(source, output, detector), 1)
            self.assertEqual(output.name, "input_faces.png")
            self.assertGreater(np.count_nonzero(cv2.imread(str(output))), 0)
            self.assertEqual(np.count_nonzero(cv2.imread(str(source))), 0)

    def test_cli_rejects_output_alias_before_loading_model(self):
        with TemporaryDirectory() as root:
            source = self.write_blank(root)
            alias = source.with_name("alias.png")
            alias.hardlink_to(source)
            original = source.read_bytes()
            with patch.object(app, "load_detector") as detector:
                result = app.main(["--image", str(source), "--output", str(alias)])
            self.assertEqual(result, 1)
            detector.assert_not_called()
            self.assertEqual(source.read_bytes(), original)

    def test_camera_is_released_even_if_window_setup_fails(self):
        capture = Mock()
        args = Namespace(camera=0, width=640, height=480, no_mirror=False)
        with patch.object(app, "open_camera", return_value=capture), \
                patch.object(app.cv2, "namedWindow", side_effect=cv2.error("no GUI")):
            with self.assertRaises(cv2.error):
                app.run_camera(args, Mock())
        capture.release.assert_called_once()

    def test_camera_is_released_on_open_failure(self):
        capture = Mock()
        capture.isOpened.return_value = False
        args = Namespace(camera=9, width=640, height=480, no_mirror=False)
        with patch.object(app, "open_camera", return_value=capture):
            with self.assertRaisesRegex(RuntimeError, "Could not open camera"):
                app.run_camera(args, Mock())
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
