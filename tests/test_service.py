"""API tests with small fake models and generated images (no real faces, no model files needed)."""

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from livecheck import config  # noqa: E402
from livecheck.pipeline import Pipeline  # noqa: E402
from service.main import create_app  # noqa: E402

FACE_ROW = [100, 100, 200, 200, 150, 170, 250, 170, 200, 220, 160, 260, 240, 260, 0.99]  # box, 5 landmarks, score


class FakeDetector:
    """Finds one face in any image with some texture, none in a flat image."""

    def detect_faces(self, image: np.ndarray) -> np.ndarray:
        has_face = image.std() > 5
        return np.array([FACE_ROW], dtype=np.float32) if has_face else np.zeros((0, 15), dtype=np.float32)

    def __call__(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        return [tuple(int(v) for v in face[:4]) for face in self.detect_faces(image)]


class FakeSpoofScorer:
    def __init__(self, spoof_probability: float) -> None:
        self.value = spoof_probability

    def spoof_probability(self, face_crop) -> float:
        return self.value


class FakeEmbedder:
    """Same image → same embedding; different images → unrelated embeddings."""

    def embed(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        seed = int(image.astype(np.int64).sum() % (2**32))
        return np.random.default_rng(seed).normal(size=config.EMBEDDING_DIM).astype(np.float32)


def make_client(spoof_probability: float = 0.001) -> TestClient:
    pipeline = Pipeline(FakeDetector(), FakeSpoofScorer(spoof_probability), FakeEmbedder())
    return TestClient(create_app(lambda: pipeline))


def jpeg(seed: int = 0, flat: bool = False) -> bytes:
    """A 400x400 JPEG: textured noise (passes the quality gate) or a flat grey image (no face)."""
    if flat:
        image = np.full((400, 400, 3), 128, dtype=np.uint8)
    else:
        image = np.clip(np.random.default_rng(seed).normal(128, 40, (400, 400, 3)), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


def upload(data: bytes, name: str = "selfie.jpg", content_type: str = "image/jpeg") -> tuple:
    return (name, data, content_type)


def test_health() -> None:
    with make_client() as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["liveness_model"] == config.LIVENESS_MODEL


def test_quality_reports_measurements_and_timing() -> None:
    with make_client() as client:
        body = client.post("/quality", files={"file": upload(jpeg())}).json()
    assert body["passed"] and body["n_faces"] == 1 and body["face_box"] == [100, 100, 200, 200]
    assert "quality" in body["timings_ms"]


def test_unsupported_file_type_is_rejected() -> None:
    with make_client() as client:
        response = client.post("/quality", files={"file": upload(b"GIF89a", "a.gif", "image/gif")})
    assert response.status_code == 415


def test_too_large_file_is_rejected() -> None:
    with make_client() as client:
        response = client.post("/quality", files={"file": upload(b"0" * (config.MAX_UPLOAD_BYTES + 1))})
    assert response.status_code == 413


def test_corrupt_image_is_rejected() -> None:
    with make_client() as client:
        response = client.post("/quality", files={"file": upload(b"definitely not a jpeg")})
    assert response.status_code == 422


def test_liveness_scores_the_face_and_needs_one() -> None:
    with make_client(spoof_probability=0.001) as client:
        body = client.post("/liveness", files={"file": upload(jpeg())}).json()
        no_face = client.post("/liveness", files={"file": upload(jpeg(flat=True))})
    assert body["is_live"] and body["live_score"] == pytest.approx(0.999)
    assert no_face.status_code == 422


def test_match_same_and_different_photos() -> None:
    with make_client() as client:
        same = client.post("/match", files={"selfie": upload(jpeg(1)), "reference": upload(jpeg(1), "ref.jpg")})
        other = client.post("/match", files={"selfie": upload(jpeg(1)), "reference": upload(jpeg(2), "ref.jpg")})
    assert same.json()["is_match"] and same.json()["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert not other.json()["is_match"]


def test_verify_accepts_live_matching_selfie() -> None:
    with make_client(spoof_probability=0.001) as client:
        body = client.post("/verify", files={"file": upload(jpeg(1)), "reference": upload(jpeg(1), "ref.jpg")}).json()
    assert body["decision"] == "accept" and body["reasons"] == []
    assert set(body["timings_ms"]) == {"quality", "liveness", "match", "total"}


def test_verify_without_reference_uses_liveness_only() -> None:
    with make_client(spoof_probability=0.001) as client:
        body = client.post("/verify", files={"file": upload(jpeg())}).json()
    assert body["decision"] == "accept" and body["match"] is None


def test_verify_rejects_spoof_and_mismatch() -> None:
    with make_client(spoof_probability=0.9) as client:
        body = client.post("/verify", files={"file": upload(jpeg(1)), "reference": upload(jpeg(2), "ref.jpg")}).json()
    assert body["decision"] == "reject"
    assert set(body["reasons"]) == {"spoof_suspected", "face_mismatch"}


def test_verify_asks_for_retake_when_quality_fails() -> None:
    with make_client() as client:
        body = client.post("/verify", files={"file": upload(jpeg(flat=True))}).json()
    assert body["decision"] == "retake" and body["reasons"] == ["no_face"]
    assert body["liveness"] is None and set(body["timings_ms"]) == {"quality", "total"}
