# Testing

Use an isolated Python environment per subproject. Run the corresponding command from that project's directory.

| Project | Install in the project's virtual environment | Test command |
|---|---|---|
| Face Detection | `python -m pip install -r requirements.txt` | `python -m unittest discover -s tests -v` |
| Pose Coach | `python -m pip install -r requirements.txt` | `python -m unittest discover -s tests -v` |
| Road Defect | `python -m pip install pytest numpy opencv-python` | `python -m pytest -q` |

The three suites also run independently in CI with Python 3.12. They use temporary files or in-memory fixtures and run without a webcam. The Road Defect tests use a fixture model and write a temporary MP4 with OpenCV. Pytest loads the package from `src` using the project's `pyproject.toml`. For real inference, follow the [Road Defect installation guide](road-defect-segmentation/README.md#install) before running the smoke checks.

## Real-model smoke checks

- **Face** — Run `python app.py --image /path/to/photo.jpg --output /tmp/photo_faces.png` with a local test image. Verify the reported count and the landmark overlay. A blank image should give no detections.
- **Pose** — Run `python -m squat_coach` and do a full squat in a side view. Check that the counter increments once and that a pose missing from the frame gives a guidance message. Use the bundled model when testing a fresh checkout.
- **Road** — Run `python -m road_defect_segmentation --image /path/to/road.jpg --device cpu`. Open the output artifacts and check that the mask dimensions equal the input dimensions and that the JSON reports the selected label. Run again with `--local-files-only` to check cache reuse.

In a manual camera test, confirm preview startup, **Q** or **Esc** exit and successful camera reopening afterward. Model accuracy depends on the input domain and requires a separate labeled evaluation dataset.
