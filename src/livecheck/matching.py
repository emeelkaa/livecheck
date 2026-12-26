"""Face matching: SFace embeddings (OpenCV Zoo) compared by cosine similarity, plus a FAISS gallery search."""

import threading
from pathlib import Path

import cv2
import numpy as np

from livecheck import config
from livecheck.quality import YuNetDetector


def normalize(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length (so the inner product equals cosine similarity)."""
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings: 1 = same direction, 0 = unrelated (clipped to [-1, 1] against rounding)."""
    return float(np.clip(np.dot(normalize(a), normalize(b)), -1.0, 1.0))


def is_match(score: float, threshold: float = config.MATCH_THRESHOLD) -> bool:
    """Whether a cosine similarity is high enough to call two faces the same person."""
    return score >= threshold


class SFaceEmbedder:
    """OpenCV Zoo SFace: aligns a face with YuNet's 5 landmarks and returns a 128-d unit-length embedding."""

    def __init__(self, model_path: Path) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Face embedding model not found: {model_path}")
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")
        self.lock = threading.Lock()  # OpenCV's network is not safe to call from several threads at once

    def embed(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Embedding of one face: image is BGR, face is one row of YuNetDetector.detect_faces()."""
        with self.lock:
            aligned = self.recognizer.alignCrop(image, face)
            feature = self.recognizer.feature(aligned)
        return normalize(feature)

def embed_largest_face(image: np.ndarray, detector: YuNetDetector, embedder: SFaceEmbedder) -> np.ndarray | None:
    """Embedding of the largest face in a BGR image, or None if no face is found."""
    faces = detector.detect_faces(image)
    if len(faces) == 0:
        return None
    largest = faces[np.argmax(faces[:, 2] * faces[:, 3])]
    return embedder.embed(image, largest)


def verification_pairs(subjects: np.ndarray, impostors_per_genuine: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs for a verification test: one same-person pair per subject with 2+ images (its first two),
    and random different-person pairs (impostors_per_genuine for every same-person pair)."""
    first_index: dict[int, int] = {}
    genuine = []
    for i, subject in enumerate(subjects):
        if subject not in first_index:
            first_index[subject] = i
        elif first_index[subject] >= 0:
            genuine.append((first_index[subject], i))
            first_index[subject] = -1  # one pair per subject

    rng = np.random.default_rng(seed)
    n_impostors = len(genuine) * impostors_per_genuine
    impostors: list[tuple[int, int]] = []
    while len(impostors) < n_impostors:
        a, b = rng.integers(0, len(subjects), size=(2, n_impostors))
        different = subjects[a] != subjects[b]
        impostors.extend(zip(a[different].tolist(), b[different].tolist(), strict=True))
    return np.array(genuine, dtype=int).reshape(-1, 2), np.array(impostors[:n_impostors], dtype=int).reshape(-1, 2)


class FaceGallery:
    """Known faces searched by cosine similarity with FAISS (exact inner product on unit-length embeddings)."""

    def __init__(self, dim: int = config.EMBEDDING_DIM) -> None:
        import faiss  # imported here so the rest of this module works without FAISS installed

        self.index = faiss.IndexFlatIP(dim)
        self.ids: list[str] = []

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, face_id: str, embedding: np.ndarray) -> None:
        """Add one known face under an ID."""
        self.index.add(normalize(embedding)[np.newaxis, :])
        self.ids.append(face_id)

    def search(self, embedding: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        """The k most similar known faces as (id, cosine similarity), best first."""
        if not self.ids:
            return []
        scores, indices = self.index.search(normalize(embedding)[np.newaxis, :], min(k, len(self.ids)))
        return [(self.ids[i], float(s)) for i, s in zip(indices[0], scores[0], strict=True)]