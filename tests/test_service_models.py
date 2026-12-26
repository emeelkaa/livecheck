"""End-to-end API test with the real ONNX models (runs only when all three are in models/)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient  # noqa: E402

from livecheck import config  # noqa: E402
from livecheck.pipeline import load_pipeline  # noqa: E402
from service.main import create_app  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_FILES = (config.FACE_DETECTOR_MODEL, config.FACE_EMBEDDER_MODEL, config.LIVENESS_ONNX)
pytestmark = pytest.mark.skipif(
    not all((MODELS_DIR / name).exists() for name in MODEL_FILES), reason="needs all three models in models/"
)


def test_real_models_load_and_answer_a_photo_without_a_face() -> None:
    noise = np.random.default_rng(0).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    image = cv2.imencode(".jpg", noise)[1].tobytes()
    with TestClient(create_app(lambda: load_pipeline(MODELS_DIR))) as client:
        assert client.get("/health").status_code == 200
        body = client.post("/verify", files={"file": ("noise.jpg", image, "image/jpeg")}).json()
    assert body["decision"] == "retake" and body["reasons"] == ["no_face"]
