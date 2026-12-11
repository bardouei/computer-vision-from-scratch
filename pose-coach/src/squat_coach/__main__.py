"""Run with python -m squat_coach."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Real-time AI squat repetition coach")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--model", help="Path to an existing MediaPipe .task model")
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("camera must be >= 0")

    try:
        from .app import run

        run(camera_index=args.camera, model_path=args.model)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
