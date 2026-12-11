"""Hugging Face SegFormer model loading and pixel predictions."""
import numpy as np

from .config import DEFAULT_MODEL, DEFAULT_REVISION

_LABEL_ALIASES = {"potholes": "pothole", "cracks": "crack"}


def _label_key(name):
    normalized = str(name).strip().casefold()
    return _LABEL_ALIASES.get(normalized, normalized)


def resolve_class(labels, label):
    """Resolve a label without guessing the meaning of an unknown class index."""
    matches = [int(index) for index, name in labels.items()
               if _label_key(name) == _label_key(label)]
    if len(matches) != 1:
        available = ", ".join(str(name) for name in labels.values()) or "(none)"
        raise ValueError(f"Expected one class named {label!r}. Available labels: {available}")
    return matches[0]


class RoadSegmenter:
    def __init__(
        self, model_id=DEFAULT_MODEL, device="auto", *, label="pothole", revision=None,
        model_subfolder=None, processor_subfolder=None, local_files_only=False,
    ):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.torch = torch
        mps_available = torch.backends.mps.is_available()
        cuda_available = torch.cuda.is_available()
        if device == "auto":
            device = "mps" if mps_available else "cuda" if cuda_available else "cpu"
        if (device == "mps" and not mps_available) or (device == "cuda" and not cuda_available):
            raise ValueError(f"The requested device {device!r} is unavailable. Use --device cpu.")
        self.device = torch.device(device)
        if revision is None and model_id == DEFAULT_MODEL:
            revision = DEFAULT_REVISION
        options = {"revision": revision, "local_files_only": local_files_only}
        self.processor = SegformerImageProcessor.from_pretrained(
            model_id, subfolder=processor_subfolder or "", **options,
        )
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_id, subfolder=model_subfolder or "", use_safetensors=True, **options,
        ).to(self.device).eval()
        self.label = _label_key(label)
        self.positive_class = resolve_class(self.model.config.id2label or {}, self.label)

    def predict(self, bgr_frame, threshold=0.5):
        """Return a uint8 mask with values 0 and 1 in the original frame size."""
        import cv2
        import torch.nn.functional as F
        from PIL import Image

        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            logits = F.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
            probabilities = logits.softmax(dim=1)[0, self.positive_class]
        return (probabilities.cpu().numpy() >= threshold).astype(np.uint8)
