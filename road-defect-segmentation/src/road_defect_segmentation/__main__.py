"""Command line interface: python -m road_defect_segmentation."""
import argparse
import sys
from pathlib import Path

import cv2

from .app import run_image, run_stream, validate_image_output, validate_video_output
from .config import Settings


def main(argv=None):
    defaults = Settings()
    parser = argparse.ArgumentParser(description="Segment road defects using pretrained SegFormer")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Input image")
    source.add_argument("--video", type=Path, help="Input video")
    source.add_argument("--camera", type=int, help="Camera index (default: 0)")
    parser.add_argument("--model", default=defaults.model, help="Hugging Face repo ID or an exported model directory")
    parser.add_argument("--revision", help="Optional Hugging Face branch, tag or commit")
    parser.add_argument("--model-subfolder", help="Relative subfolder containing the model files")
    parser.add_argument("--processor-subfolder", help="Relative subfolder containing the processor configuration")
    parser.add_argument("--local-files-only", action="store_true", help="Read a local directory or an existing cache")
    parser.add_argument("--label", default=defaults.label, help="Model label to segment (default: pothole)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--min-area", type=int, default=defaults.min_area)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--output", type=Path, help="Image output directory or MP4 output path")
    parser.add_argument("--no-display", action="store_true", help="Disable video preview")
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1 or not 0 <= args.alpha <= 1 or args.min_area < 0:
        parser.error("threshold/alpha must be in [0,1] and min-area must be >= 0")
    if args.camera is not None and args.camera < 0:
        parser.error("camera must be >= 0")
    if args.image and not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.video and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")

    stream = args.video if args.video is not None else (defaults.camera if args.camera is None else args.camera)
    try:
        if args.image is not None:
            image_output = validate_image_output(args.image, args.output or "outputs")
        else:
            validate_video_output(stream, args.output)

        from .model import RoadSegmenter

        segmenter = RoadSegmenter(
            model_id=args.model, device=args.device, label=args.label, revision=args.revision,
            model_subfolder=args.model_subfolder, processor_subfolder=args.processor_subfolder,
            local_files_only=args.local_files_only,
        )
        if args.image is not None:
            run_image(args.image, image_output, segmenter, args.threshold, args.alpha, args.min_area)
        else:
            run_stream(stream, segmenter, args.threshold, args.alpha, args.min_area,
                       output=args.output, display=not args.no_display)
    except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
