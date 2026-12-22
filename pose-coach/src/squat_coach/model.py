"""Find or cache the MediaPipe pose model."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve
from zipfile import BadZipFile, ZipFile

from .config import MODEL_PATH, MODEL_URL

BUNDLED_MODEL = Path(__file__).resolve().parents[2] / "pose_landmarker_lite.task"
_REQUIRED_MODEL_ENTRIES = ("pose_detector.tflite", "pose_landmarks_detector.tflite")


def _usable(path):
    try:
        if not path.is_file():
            return False
        with ZipFile(path) as archive:
            for name in _REQUIRED_MODEL_ENTRIES:
                entry = archive.getinfo(name)
                if entry.is_dir() or not entry.file_size or not entry.compress_size:
                    return False
                # Check the local header and entry bounds without reading the weights.
                with archive.open(entry):
                    pass
    except (BadZipFile, KeyError, OSError, RuntimeError, UnicodeError):
        return False
    return True


def ensure_model(path=None):
    if path is not None:
        explicit = Path(path).expanduser()
        if not _usable(explicit):
            raise ValueError(f"Expected a local MediaPipe .task archive: {explicit}")
        return explicit

    if _usable(BUNDLED_MODEL):
        return BUNDLED_MODEL
    if _usable(MODEL_PATH):
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading MediaPipe pose model...")
    with NamedTemporaryFile(prefix=".pose-", suffix=".task", dir=MODEL_PATH.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        urlretrieve(MODEL_URL, pending)
        if not _usable(pending):
            raise RuntimeError("The download is not a MediaPipe .task archive")
        pending.replace(MODEL_PATH)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError("Could not cache the pose model. Supply a local file with --model.") from exc
    finally:
        pending.unlink(missing_ok=True)
    return MODEL_PATH


def create_landmarker(model_path):
    import mediapipe as mp
    return mp.tasks.vision.PoseLandmarker.create_from_options(
        mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
