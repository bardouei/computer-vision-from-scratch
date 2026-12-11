"""Default model and inference parameters."""
from dataclasses import dataclass

DEFAULT_MODEL = "onebeans/segformer_crack_detection"
DEFAULT_REVISION = "796c5caa4c68ed5333e375459f83258fa087f392"


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    label: str = "pothole"
    threshold: float = 0.5
    alpha: float = 0.45
    min_area: int = 50
    camera: int = 0
