"""Tests for livecheck.export (need PyTorch, ONNX and ONNX Runtime; run on Colab)."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")

from PIL import Image  # noqa: E402

from livecheck import config  # noqa: E402
from livecheck.export import export_onnx, max_probability_difference  # noqa: E402
from livecheck.liveness import LivenessModel, to_model_input  # noqa: E402
from livecheck.train import build_model, build_transforms  # noqa: E402


def test_numpy_preprocessing_matches_the_training_eval_transform() -> None:
    pixels = np.random.default_rng(0).integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    crop = Image.fromarray(pixels)
    expected = build_transforms(train=False)(crop).numpy()
    assert np.allclose(to_model_input(crop)[0], expected, atol=1e-5)


def test_onnx_export_matches_pytorch_for_any_batch_size(tmp_path: Path) -> None:
    model = build_model("mobilenet_v3_large", pretrained=False).eval()
    onnx_path = export_onnx(model, tmp_path / "liveness.onnx")
    for batch_size in (1, 4):
        images = torch.randn(batch_size, 3, config.INPUT_SIZE, config.INPUT_SIZE)
        assert max_probability_difference(model, onnx_path, images) < config.ONNX_TOLERANCE

    crop = Image.fromarray(np.random.default_rng(1).integers(0, 255, size=(224, 224, 3), dtype=np.uint8))
    with torch.no_grad():
        torch_prob = torch.sigmoid(model(torch.from_numpy(to_model_input(crop)))).item()
    assert LivenessModel(onnx_path).spoof_probability(crop) == pytest.approx(torch_prob, abs=config.ONNX_TOLERANCE)