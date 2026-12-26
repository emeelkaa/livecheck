"""The verification pipeline behind the API: quality gate → liveness → face match → decision.

Models are passed in, so tests can use small fakes instead of the real ONNX models.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np
from PIL import Image

from livecheck import config
from livecheck.crops import crop_around_box
from livecheck.matching import cosine_similarity, is_match, normalize
from livecheck.quality import Box, QualityReport, check_quality, largest_box

Decision = Literal["accept", "reject", "retake"]


class Detector(Protocol):
    def __call__(self, image: np.ndarray) -> list[Box]: ...
    def detect_faces(self, image: np.ndarray) -> np.ndarray: ...


class SpoofScorer(Protocol):
    def spoof_probability(self, face_crop: Image.Image) -> float: ...


class Embedder(Protocol):
    def embed(self, image: np.ndarray, face: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class LivenessResult:
    spoof_probability: float  # 0 = surely live, 1 = surely spoof
    live_score: float  # 1 - spoof_probability
    is_live: bool
    threshold: float


@dataclass(frozen=True)
class MatchResult:
    similarity: float  # cosine similarity of the two face embeddings
    is_match: bool
    threshold: float


@dataclass(frozen=True)
class VerifyResult:
    decision: Decision
    reasons: tuple[str, ...]  # why it was not accepted; empty when accepted
    quality: QualityReport
    liveness: LivenessResult | None  # None when the quality gate already failed
    match: MatchResult | None  # None without a reference photo, or when an earlier step failed
    timings_ms: dict[str, float]


def elapsed_ms(start: float) -> float:
    """Milliseconds since a time.perf_counter() reading."""
    return round((time.perf_counter() - start) * 1000, 2)


class Pipeline:
    """Runs the checks on BGR images (as decoded by OpenCV)."""

    def __init__(
        self,
        detector: Detector,
        spoof_scorer: SpoofScorer,
        embedder: Embedder,
        liveness_threshold: float = config.LIVENESS_THRESHOLD,
        match_threshold: float = config.MATCH_THRESHOLD,
    ) -> None:
        self.detector = detector
        self.spoof_scorer = spoof_scorer
        self.embedder = embedder
        self.liveness_threshold = liveness_threshold
        self.match_threshold = match_threshold

    def quality(self, image: np.ndarray) -> QualityReport:
        """The OpenCV quality gate."""
        return check_quality(image, self.detector)

    def largest_face(self, image: np.ndarray) -> Box | None:
        """Box of the largest detected face, or None."""
        boxes = self.detector(image)
        return largest_box(boxes) if boxes else None

    def liveness(self, image: np.ndarray, face_box: Box) -> LivenessResult:
        """Spoof probability of the face, cropped exactly like the training crops (square, 1.5x the face)."""
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        spoof = self.spoof_scorer.spoof_probability(crop_around_box(rgb, face_box))
        return LivenessResult(spoof, 1.0 - spoof, spoof < self.liveness_threshold, self.liveness_threshold)

    def embedding(self, image: np.ndarray) -> np.ndarray | None:
        """Embedding of the largest face, or None if there is no face."""
        faces = self.detector.detect_faces(image)
        if len(faces) == 0:
            return None
        largest = faces[np.argmax(faces[:, 2] * faces[:, 3])]
        return normalize(self.embedder.embed(image, largest))

    def match(self, selfie: np.ndarray, reference: np.ndarray) -> MatchResult | None:
        """Compare the largest faces of two images; None if either has no face."""
        selfie_embedding, reference_embedding = self.embedding(selfie), self.embedding(reference)
        if selfie_embedding is None or reference_embedding is None:
            return None
        similarity = cosine_similarity(selfie_embedding, reference_embedding)
        return MatchResult(similarity, is_match(similarity, self.match_threshold), self.match_threshold)

    def verify(self, selfie: np.ndarray, reference: np.ndarray | None = None) -> VerifyResult:
        """Full check: retake if the photo is unusable, reject if it looks spoofed or doesn't match, else accept."""
        timings: dict[str, float] = {}
        started = time.perf_counter()

        step = time.perf_counter()
        quality = self.quality(selfie)
        timings["quality"] = elapsed_ms(step)
        if not quality.passed:
            timings["total"] = elapsed_ms(started)
            return VerifyResult("retake", quality.reasons, quality, None, None, timings)

        step = time.perf_counter()
        liveness = self.liveness(selfie, quality.face_box)
        timings["liveness"] = elapsed_ms(step)

        match, reasons = None, []
        if reference is not None:
            step = time.perf_counter()
            match = self.match(selfie, reference)
            timings["match"] = elapsed_ms(step)
            if match is None:
                reasons.append("no_face_in_reference")
            elif not match.is_match:
                reasons.append("face_mismatch")
        if not liveness.is_live:
            reasons.append("spoof_suspected")

        timings["total"] = elapsed_ms(started)
        decision: Decision = "accept"
        if "no_face_in_reference" in reasons:
            decision = "retake"
        elif reasons:
            decision = "reject"
        return VerifyResult(decision, tuple(reasons), quality, liveness, match, timings)


def load_pipeline(models_dir: Path) -> Pipeline:
    """Build the pipeline from the three ONNX models in models_dir."""
    from livecheck.liveness import LivenessModel
    from livecheck.matching import SFaceEmbedder
    from livecheck.quality import YuNetDetector

    return Pipeline(
        detector=YuNetDetector(models_dir / config.FACE_DETECTOR_MODEL),
        spoof_scorer=LivenessModel(models_dir / config.LIVENESS_ONNX),
        embedder=SFaceEmbedder(models_dir / config.FACE_EMBEDDER_MODEL),
    )
