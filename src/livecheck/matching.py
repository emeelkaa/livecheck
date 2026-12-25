"""Face matching: SFace embeddings (OpenCV Zoo) compared by cosine similarity, plus a FAISS gallery search."""

from pathlib import Path

import cv2
import numpy as np

from livecheck import config


def normalize(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length (so the inner product equals cosine similarity)."""
    vector = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings: 1 = same direction, 0 = unrelated."""
    return float(np.dot(normalize(a), normalize(b)))


def is_match(score: float, threshold: float = config.MATCH_THRESHOLD) -> bool:
    """Whether a cosine similarity is high enough to call two faces the same person."""
    return score >= threshold


class SFaceEmbedder:
    """OpenCV Zoo SFace: aligns a face with YuNet's 5 landmarks and returns a 128-d unit-length embedding."""

    def __init__(self, model_path: Path) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Face embedding model not found: {model_path}")
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def embed(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Embedding of one face: image is BGR, face is one row of YuNetDetector.detect_faces()."""
        aligned = self.recognizer.alignCrop(image, face)
        return normalize(self.recognizer.feature(aligned))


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