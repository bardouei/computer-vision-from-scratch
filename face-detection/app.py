from __future__ import annotations

import argparse
import platform
import sys
import tempfile
import time
from pathlib import Path

import cv2

from uniface.constants import YOLOv8FaceWeights
from uniface.detection import YOLOv8Face
from uniface.model_store import set_cache_dir


LANDMARK_NAMES = (
    "left_eye",
    "right_eye",
    "nose",
    "left_mouth",
    "right_mouth",
)


def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam with a sensible backend for the current OS."""
    system = platform.system().lower()

    if system == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    elif system == "windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)

    return cap


def draw_face(frame, face) -> None:
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    confidence = float(face.confidence)

    # Face bounding box and confidence
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        frame,
        f"face {confidence:.2f}",
        (x1, max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Five landmarks: left eye, right eye, nose, left mouth, right mouth
    if face.landmarks is not None:
        for name, point in zip(LANDMARK_NAMES, face.landmarks):
            px, py = int(point[0]), int(point[1])
            cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)
            cv2.putText(
                frame,
                name,
                (px + 6, py - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8-Lite-S face and landmark detection")
    input_options = parser.add_mutually_exclusive_group()
    input_options.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    input_options.add_argument("--image", type=Path, help="Detect faces in an image without opening a window")
    parser.add_argument("--output", type=Path, help="Annotated image path (default: INPUT_faces.png)")
    parser.add_argument("--confidence", type=float, default=0.50, help="Minimum face confidence (default: 0.50)")
    parser.add_argument("--width", type=int, default=1280, help="Requested webcam width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Requested webcam height (default: 720)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored webcam preview")
    args = parser.parse_args(argv)
    if not 0 <= args.confidence <= 1:
        parser.error("confidence must be between 0 and 1")
    if args.camera < 0 or args.width <= 0 or args.height <= 0:
        parser.error("camera must be >= 0 and frame dimensions must be positive")
    if args.output and args.image is None:
        parser.error("--output requires --image")
    if args.image is not None and not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    return args


def load_detector(confidence=0.50, *, model_dir=None):
    if model_dir is None:
        model_dir = Path(__file__).resolve().parent / "models"
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    set_cache_dir(str(model_dir))
    return YOLOv8Face(
        model_name=YOLOv8FaceWeights.YOLOV8_LITE_S,
        confidence_threshold=confidence,
        nms_threshold=0.45,
        nms_mode="numpy",
        providers=["CPUExecutionProvider"],
    )


def annotate_faces(frame, detector) -> int:
    faces = detector.detect(frame)
    for face in faces:
        draw_face(frame, face)
    return len(faces)


def image_output_path(source: Path, output: Path | None) -> Path:
    output = output if output is not None else source.with_name(f"{source.stem}_faces.png")
    if source.resolve() == output.resolve() or (
        source.exists() and output.exists() and source.samefile(output)
    ):
        raise ValueError("Image output must be different from the input")
    return output


def run_image(source: Path, output: Path, detector) -> int:
    output = image_output_path(source, output)
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"Could not read image: {source}")
    count = annotate_faces(frame, detector)
    ok, encoded = cv2.imencode(output.suffix.lower(), frame)
    if not ok:
        raise RuntimeError(f"Could not encode annotated image: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".faces-", dir=output.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(encoded.tobytes())
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return count


def run_camera(args, detector) -> None:
    cap = open_camera(args.camera)
    window_name = "YOLOv8-Lite-S Face + 5 Landmarks | Q / ESC = quit"
    window_open = False
    try:
        if not cap.isOpened():
            message = f"Could not open camera {args.camera}. Try a different camera index."
            if sys.platform == "darwin":
                message += " Check Camera permissions in System Settings."
            raise RuntimeError(message)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        window_open = True
        previous_time = time.perf_counter()
        smoothed_fps = 0.0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read a frame from the webcam")
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            count = annotate_faces(frame, detector)
            now = time.perf_counter()
            current_fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            smoothed_fps = current_fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * current_fps
            cv2.putText(
                frame, f"Faces: {count} | FPS: {smoothed_fps:.1f}", (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        if window_open:
            cv2.destroyAllWindows()


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.image is not None:
            output = image_output_path(args.image, args.output)
            count = run_image(args.image, output, load_detector(args.confidence))
            print(f"Faces: {count}. Saved annotated image to {output}")
        else:
            run_camera(args, load_detector(args.confidence))
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
