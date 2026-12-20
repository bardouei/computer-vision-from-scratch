# Computer Vision From Scratch

[![Python CI](https://github.com/bardouei/computer-vision-from-scratch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/bardouei/computer-vision-from-scratch/actions/workflows/ci.yml)

[Contributing](CONTRIBUTING.md) · [Change log](CHANGELOG.md)

Three Python projects illustrate how to build computer-vision applications around pretrained models. Each owns its inputs, inference and output handling. The Python inference pipelines are implemented here, and model weights are sourced from UniFace, MediaPipe and Hugging Face.

| Project | Pipeline | Inputs and outputs |
|---|---|---|
| [Face Detection](face-detection/README.md) | UniFace YOLOv8 and ONNX Runtime | Webcam preview or an annotated image with boxes and five landmarks per face |
| [Pose Coach](pose-coach/README.md) | MediaPipe Pose Landmarker and a squat state machine | Webcam preview, knee angle and repetition count |
| [Road Defect Segmentation](road-defect-segmentation/README.md) | SegFormer and mask postprocessing | Image, video or webcam, with a mask and coverage report for images and an optional overlay MP4 for video |

## Install and run

Use Python 3.12 when starting a new environment. Enter the subproject directory and install its own requirements. The projects have different inference dependencies, so give each one a virtual environment.

```sh
cd pose-coach
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m squat_coach
```

See each guide for platform requirements, CLI options, model sources and examples. The face and pose weights are included in a source checkout. Road Defect downloads a pinned checkpoint on first use and can load it from a local snapshot later.

## Sample inputs and outputs

These examples use controlled test inputs. You can reproduce them without a camera or a model download.

| Pipeline | Input | Expected result |
|---|---|---|
| [Face detection](face-detection/tests/test_app.py#L20-L33) | A blank `input.png` and one simulated detection with five landmarks | The count is `1`. The app writes `input_faces.png` and leaves the source unchanged. |
| [Pose coach](pose-coach/tests/test_counter.py#L7-L18) | Knee angles of 170°, 130°, 90°, 130°, 170° | One repetition, ending in `UP`. A shallower sequence of 170°, 125°, 170° counts zero. |
| [Road segmentation](road-defect-segmentation/tests/test_pipeline.py#L35-L45) | A 360 × 160 frame with a simulated 10 × 10 crack mask | The JSON report records 100 defect pixels and 0.17% coverage. The app saves the mask and overlay separately. |

The automated suites use fixed coordinates, fixture detections, synthetic files and temporary directories. They cover behavior that previously caused incorrect squat states or overwrote an input video. [Run the tests and live-model checks](TESTING.md)
