# Testing

Use an isolated Python environment per subproject. Run the corresponding command from that project's directory.

| Project | Deterministic tests | Extra test dependency |
|---|---|---|
| Face Detection | `python -m unittest discover -s tests -v` | None |
| Pose Coach | `python -m unittest discover -s tests -v` | None |
| Road Defect | `python -m pytest -q` | Install `-e '.[dev]'` |

The three suites also run independently in CI with Python 3.12. They use temporary files or in-memory fixtures and run without a webcam. The Road Defect suite uses an OpenCV MP4 writer to exercise the real video file path. Its fixture tests need OpenCV, NumPy and pytest. The PyTorch stack is required for real inference.

## Real-model smoke checks

- **Face** — Run `python app.py --image /path/to/photo.jpg --output /tmp/photo_faces.png` with a local test image. Verify the reported count and the landmark overlay. A blank image should give no detections.
- **Pose** — Run `python -m squat_coach` and do a full squat in a side view. Check that the counter increments once and that a pose missing from the frame gives a guidance message. Use the bundled model when testing a fresh checkout.
- **Road** — Run `python -m road_defect_segmentation --image /path/to/road.jpg --device cpu`. Open the output artifacts and check that the mask dimensions equal the input dimensions and that the JSON reports the selected label. Run again with `--local-files-only` to check cache reuse.

In a manual camera test, confirm preview startup, **Q** or **Esc** exit and successful camera reopening afterward. Model accuracy depends on the input domain and requires a separate labeled evaluation dataset.
