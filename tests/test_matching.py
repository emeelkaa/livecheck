"""Tests for livecheck.matching. Model tests run only after scripts/download_models.sh has been run."""

from pathlib import Path

import numpy as np
import pytest

from livecheck import config
from livecheck.matching import (
    SFaceEmbedder,
    cosine_similarity,
    embed_largest_face,
    is_match,
    normalize,
    verification_pairs,
)
from livecheck.quality import YuNetDetector

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
SFACE_PATH = MODELS_DIR / config.FACE_EMBEDDER_MODEL
YUNET_PATH = MODELS_DIR / config.FACE_DETECTOR_MODEL
needs_sface = pytest.mark.skipif(not SFACE_PATH.exists(), reason="run scripts/download_models.sh first")
needs_yunet = pytest.mark.skipif(not YUNET_PATH.exists(), reason="run scripts/download_models.sh first")


def random_unit_vectors(n: int, seed: int = 0) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(n, config.EMBEDDING_DIM)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_normalize_gives_unit_length() -> None:
    assert np.linalg.norm(normalize(np.array([3.0, 4.0]))) == pytest.approx(1.0)


def test_cosine_similarity_of_same_opposite_and_orthogonal_vectors() -> None:
    a, b = np.array([1.0, 0.0]), np.array([0.0, 2.0])
    assert cosine_similarity(a, 5 * a) == pytest.approx(1.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_is_match_uses_threshold_inclusively() -> None:
    assert is_match(config.MATCH_THRESHOLD) and not is_match(config.MATCH_THRESHOLD - 0.001)


def test_gallery_returns_the_closest_face_first() -> None:
    pytest.importorskip("faiss")
    from livecheck.matching import FaceGallery

    gallery = FaceGallery()
    assert gallery.search(random_unit_vectors(1)[0]) == []
    vectors = random_unit_vectors(3)
    for i, vector in enumerate(vectors):
        gallery.add(f"person_{i}", vector)

    query = vectors[1] + 0.05 * random_unit_vectors(1, seed=1)[0]
    results = gallery.search(query, k=2)
    assert len(gallery) == 3 and len(results) == 2
    assert results[0][0] == "person_1" and results[0][1] > results[1][1]


@needs_sface
def test_sface_embedding_is_unit_length_and_repeatable() -> None:
    image = np.random.default_rng(0).integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
    landmarks = [110, 120, 190, 120, 150, 160, 120, 200, 180, 200]  # eyes, nose, mouth corners
    face = np.array([[75, 75, 150, 150, *landmarks, 0.99]], dtype=np.float32)
    embedder = SFaceEmbedder(SFACE_PATH)
    first, second = embedder.embed(image, face), embedder.embed(image, face)
    assert first.shape == (config.EMBEDDING_DIM,)
    assert np.linalg.norm(first) == pytest.approx(1.0, abs=1e-5)
    assert cosine_similarity(first, second) == pytest.approx(1.0, abs=1e-5)


@needs_yunet
@pytest.mark.parametrize("shape", [(240, 320, 3), (3088, 2316, 3)])  # small image, and a phone-photo size
def test_yunet_finds_no_face_in_a_blank_image(shape: tuple[int, int, int]) -> None:
    assert YuNetDetector(YUNET_PATH).detect_faces(np.zeros(shape, np.uint8)).shape == (0, 15)


def test_embedder_reports_missing_model_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SFaceEmbedder(tmp_path / "missing.onnx")


def test_verification_pairs_are_correctly_labelled() -> None:
    subjects = np.array([1, 2, 1, 3, 2, 1, 4])
    genuine, impostors = verification_pairs(subjects, impostors_per_genuine=5, seed=0)
    assert genuine.tolist() == [[0, 2], [1, 4]]  # one pair per subject with 2+ images
    assert len(impostors) == 10
    assert all(subjects[a] != subjects[b] for a, b in impostors)


@needs_sface
@needs_yunet
def test_embed_largest_face_returns_none_without_a_face() -> None:
    blank = np.zeros((240, 320, 3), np.uint8)
    assert embed_largest_face(blank, YuNetDetector(YUNET_PATH), SFaceEmbedder(SFACE_PATH)) is None