# AI Squat Pose Coach

A webcam application that counts squats using MediaPipe Pose Landmarker, OpenCV and an angle-based state machine. The [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) provides the landmarks.

## Install

Inside `pose-coach`, use a Python version with a MediaPipe wheel for your OS and architecture. Python 3.12 is a good starting point.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Run

```sh
python -m squat_coach
squat-coach --camera 1
python -m squat_coach --model /path/to/pose_landmarker_lite.task
```

Stand sideways so the left hip, knee and ankle are visible. Press **Q** or **Esc** to exit. Grant camera permission if your OS asks. The model in this checkout is used by default. When running an installed copy without that file, the app checks its cache at `~/.cache/ai-squat-pose-coach/pose_landmarker_lite.task` and downloads a copy when required. An explicit `--model` must be an existing MediaPipe task archive.

## How counting works

1. MediaPipe estimates the left hip, knee and ankle. Any reported visibility or presence below 0.5 discards the measurement.
2. The app scales x by image width and y by height before measuring the knee angle. This preserves the geometry of rectangular frames.
3. An angle below 100° sets `DOWN`. An angle above 160° sets `UP`. The inclusive range between the thresholds sets `MOVING`.
4. A transition back to `UP` after reaching `DOWN` increments the count once. Short tracking gaps preserve the current repetition.

These thresholds give geometric feedback from a side view. Camera angle, hidden joints and loss of tracking affect the result. Once a full second has elapsed since the last valid angle, the counter drops the unfinished repetition and keeps the completed count. While measurements remain missing, the panel shows `LOST`. If the camera stalls, the same timeout applies when frames resume.

## Code and tests

`app.py` owns the camera and frame loop. `geometry.py` measures angles, `counter.py` handles counting, `model.py` finds or caches model weights, and `overlay.py` renders feedback.

```sh
python -m unittest discover -s tests -v
```

The tests cover angle calculations, confidence thresholds, counting transitions, bundled model selection and cache recovery. Tracking integration tests feed synthetic landmarks through angle measurement and repetition counting, using a mocked monotonic clock to verify dropouts, recovery and the timeout boundary. These tests run without a camera or real-time waits. [Test commands for all three projects](../TESTING.md)
