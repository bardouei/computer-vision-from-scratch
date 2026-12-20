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

## Tests

The automated suites use fixed coordinates, fixture detections, synthetic files and temporary directories. They cover behavior that previously caused incorrect squat states or overwrote an input video. [Run the tests and live-model checks](TESTING.md)
