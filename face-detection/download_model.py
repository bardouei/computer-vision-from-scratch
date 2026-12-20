"""Preload the UniFace model in the local models directory."""
from pathlib import Path

from app import load_detector


def main():
    model_dir = Path(__file__).resolve().parent / "models"
    load_detector(model_dir=model_dir)
    print(f"Model cache: {model_dir}")


if __name__ == "__main__":
    main()
