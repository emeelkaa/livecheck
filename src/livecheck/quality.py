"""Image quality gate, OpenCV only: one face found, big enough, sharp enough, well lit.

Runs before liveness and matching, so bad photos are rejected early with a clear reason.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from livecheck import config

Box = tuple[int, int, int, int]  # x, y, width, height in pixels
FaceDetector = Callable[[np.ndarray], list[Box]]  # BGR image → face boxes


@dataclass(frozen=True)
class QualityReport:
    """Result of the quality gate for one image."""

    passed: bool
    reasons: tuple[str, ...]  # empty when passed
    n_faces: int
    face_box: Box | None  # largest face, if any
    face_size: int  # shorter side of the face box, pixels
    sharpness: float  # variance of the Laplacian on the resized face region
    brightness: float  # mean grey level of the face region, 0-255


class YuNetDetector:
    """OpenCV's YuNet face detector (OpenCV Zoo ONNX model), callable on a BGR image."""

    def __init__(self, model_path: Path, score_threshold: float = config.FACE_DETECTOR_SCORE) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Face detector model not found: {model_path}")
        self.detector = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold)
        self.lock = threading.Lock()  # the detector keeps per-call state (input size), so one call at a time

    def detect_faces(self, image: np.ndarray) -> np.ndarray:
        """Raw YuNet output: one row per face (x, y, w, h, 5 landmark points, score), shape (n_faces, 15).

        Large photos are scaled down for detection (YuNet misses very large faces, e.g. in phone selfies);
        the returned coordinates are always in the original image.
        """
        height, width = image.shape[:2]
        scale = min(1.0, config.DETECTION_MAX_SIDE / max(height, width))
        small = image
        if scale < 1.0:
            small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        with self.lock:
            self.detector.setInputSize((small.shape[1], small.shape[0]))
            _, faces = self.detector.detect(small)
        if faces is None:
            return np.zeros((0, 15), dtype=np.float32)
        return rescale_faces(faces, scale)

    def __call__(self, image: np.ndarray) -> list[Box]:
        return [tuple(int(v) for v in face[:4]) for face in self.detect_faces(image)]


def rescale_faces(faces: np.ndarray, scale: float) -> np.ndarray:
    """Map YuNet rows found on an image resized by `scale` back to the original image (the score is unchanged)."""
    rescaled = faces.astype(np.float32).copy()
    rescaled[:, :14] /= scale  # box (4 values) and 5 landmark points (10 values)
    return rescaled


def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into a BGR image; raise ValueError if the bytes aren't an image."""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")
    return image


def largest_box(boxes: list[Box]) -> Box:
    """The box with the biggest area."""
    return max(boxes, key=lambda box: box[2] * box[3])


def face_region(image: np.ndarray, box: Box, size: int = config.QUALITY_REGION_SIZE) -> np.ndarray:
    """Grey face region, clipped to the image and resized to size x size (so sharpness is scale-independent)."""
    x, y, w, h = box
    height, width = image.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    grey = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (size, size), interpolation=cv2.INTER_AREA)


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian: low for blurry images, high for sharp ones."""
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def brightness(grey: np.ndarray) -> float:
    """Mean grey level, 0 (black) to 255 (white)."""
    return float(grey.mean())


def check_quality(image: np.ndarray, detector: FaceDetector) -> QualityReport:
    """Run all quality checks on a BGR image and list every reason it fails."""
    boxes = detector(image)
    if not boxes:
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return QualityReport(False, ("no_face",), 0, None, 0, sharpness(grey), brightness(grey))

    box = largest_box(boxes)
    region = face_region(image, box)
    face_size = min(box[2], box[3])
    face_sharpness, face_brightness = sharpness(region), brightness(region)

    reasons = []
    if len(boxes) > 1:
        reasons.append("multiple_faces")
    if face_size < config.MIN_FACE_SIZE:
        reasons.append("face_too_small")
    if face_sharpness < config.MIN_SHARPNESS:
        reasons.append("too_blurry")
    if face_brightness < config.MIN_BRIGHTNESS:
        reasons.append("too_dark")
    if face_brightness > config.MAX_BRIGHTNESS:
        reasons.append("too_bright")

    return QualityReport(
        passed=not reasons,
        reasons=tuple(reasons),
        n_faces=len(boxes),
        face_box=box,
        face_size=face_size,
        sharpness=face_sharpness,
        brightness=face_brightness,
    )