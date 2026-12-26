"""Liveness inference with ONNX Runtime, no PyTorch: face crop → spoof probability.

Preprocessing matches the evaluation transform used in training (resize, scale to 0-1, ImageNet normalisation).
"""

from pathlib import Path

import numpy as np
from PIL import Image

from livecheck import config

MEAN = np.array(config.IMAGENET_MEAN, dtype=np.float32)
STD = np.array(config.IMAGENET_STD, dtype=np.float32)


def to_model_input(face_crop: Image.Image, size: int = config.INPUT_SIZE) -> np.ndarray:
    """RGB face crop → normalised float32 batch of one, shape (1, 3, size, size)."""
    image = face_crop.convert("RGB").resize((size, size), Image.BILINEAR)
    array = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
    return array.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Logit → probability."""
    return 1.0 / (1.0 + np.exp(-logits))


class LivenessModel:
    """The exported liveness CNN, run with ONNX Runtime on CPU."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort  # imported here so preprocessing works without ONNX Runtime installed

        if not Path(onnx_path).exists():
            raise FileNotFoundError(f"Liveness model not found: {onnx_path}")
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def spoof_probability(self, face_crop: Image.Image) -> float:
        """Probability that the face crop is a spoof (print, screen, mask), 0 to 1."""
        logits = self.session.run(None, {self.input_name: to_model_input(face_crop)})[0]
        return float(sigmoid(logits.ravel()[0]))