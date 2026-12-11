"""Image, video and camera inference workflows."""
from pathlib import Path
import json
import tempfile

import cv2

from .geometry import filter_small_regions, summarize
from .overlay import draw_info, render_overlay


def process_frame(frame, segmenter, threshold=0.5, alpha=0.45, min_area=50):
    mask = filter_small_regions(segmenter.predict(frame, threshold=threshold), min_area=min_area)
    stats = summarize(mask)
    stats["label"] = getattr(segmenter, "label", "pothole")
    preview = draw_info(render_overlay(frame, mask, alpha=alpha), stats["coverage_percent"], stats["label"])
    return preview, mask * 255, stats


def run_image(source, output, segmenter, threshold=0.5, alpha=0.45, min_area=50):
    source = Path(source)
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"Cannot read image: {source}")
    preview, mask, stats = process_frame(frame, segmenter, threshold, alpha, min_area)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    # Encode all three outputs before publishing them to the destination.
    with tempfile.TemporaryDirectory(prefix=".road-", dir=output) as directory:
        temporary = Path(directory)
        overlay_path = temporary / f"{source.stem}_overlay.png"
        mask_path = temporary / f"{source.stem}_mask.png"
        stats_path = temporary / f"{source.stem}_stats.json"
        if not cv2.imwrite(str(overlay_path), preview):
            raise RuntimeError("Could not write overlay")
        if not cv2.imwrite(str(mask_path), mask):
            raise RuntimeError("Could not write mask")
        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        for path in (overlay_path, mask_path, stats_path):
            path.replace(output / path.name)
    print(f"Saved results to: {output}")


def validate_video_output(source, output):
    """Reject a video file used as its own output, including existing aliases."""
    if output is None:
        return None
    path = Path(output)
    if path.suffix.lower() != ".mp4":
        raise ValueError("Video output must have an .mp4 extension")
    if not isinstance(source, int):
        original = Path(source)
        if original.resolve() == path.resolve() or (
            original.exists() and path.exists() and original.samefile(path)
        ):
            raise ValueError("Video output must be different from the input")
    return path


def run_stream(source, segmenter, threshold=0.5, alpha=0.45, min_area=50, output=None, display=True):
    path = validate_video_output(source, output)
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    writer = None
    temporary = None
    frames = 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video/camera: {source}")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if frames == 0 or isinstance(source, int):
                    raise RuntimeError(f"Could not read a frame from video/camera: {source}")
                break
            preview, _, _ = process_frame(frame, segmenter, threshold, alpha, min_area)
            if path is not None and writer is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(prefix=".road-", suffix=".mp4", dir=path.parent, delete=False) as file:
                    temporary = Path(file.name)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not 1 <= fps <= 240:
                    fps = 24.0
                height, width = preview.shape[:2]
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {path}")
            if writer is not None:
                writer.write(preview)
            frames += 1
            if display:
                cv2.imshow("Road Defect Segmentation - press Q to exit", preview)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

        if writer is not None:
            writer.release()
            writer = None
            temporary.replace(path)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if display:
            cv2.destroyAllWindows()
