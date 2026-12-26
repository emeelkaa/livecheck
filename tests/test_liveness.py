"""Tests for livecheck.liveness (ONNX Runtime inference without PyTorch)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from livecheck import config
from livecheck.liveness import LivenessModel, sigmoid, to_model_input


def test_to_model_input_shape_dtype_and_normalisation() -> None:
    white = Image.new("RGB", (300, 260), color=(255, 255, 255))
    batch = to_model_input(white)
    assert batch.shape == (1, 3, config.INPUT_SIZE, config.INPUT_SIZE) and batch.dtype == np.float32
    expected = (1.0 - np.array(config.IMAGENET_MEAN)) / np.array(config.IMAGENET_STD)
    assert np.allclose(batch[0, :, 0, 0], expected, atol=1e-5)


def test_sigmoid() -> None:
    assert sigmoid(np.array(0.0)) == 0.5
    assert sigmoid(np.array(20.0)) > 0.999


def mean_pixel_model(path: Path) -> Path:
    """A tiny ONNX model (no PyTorch needed): logit = mean of all input values."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    size = config.INPUT_SIZE
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["image"], ["mean"], axes=[1, 2, 3], keepdims=1),
            helper.make_node("Flatten", ["mean"], ["logit"], axis=1),
        ],
        "mean_pixel",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, size, size])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["batch", 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_liveness_model_runs_onnx_and_returns_a_probability(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    model = LivenessModel(mean_pixel_model(tmp_path / "mean.onnx"))
    crop = Image.new("RGB", (224, 224), color=(120, 80, 60))
    expected = float(sigmoid(np.array(to_model_input(crop).mean())))
    assert model.spoof_probability(crop) == pytest.approx(expected, abs=config.ONNX_TOLERANCE)


def test_liveness_model_reports_missing_file(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    with pytest.raises(FileNotFoundError):
        LivenessModel(tmp_path / "missing.onnx")