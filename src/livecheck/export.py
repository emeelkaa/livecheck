"""ONNX export of the liveness model, plus a check that ONNX Runtime gives the same output as PyTorch."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from livecheck import config
from livecheck.liveness import sigmoid


def export_onnx(model: nn.Module, onnx_path: Path, input_size: int = config.INPUT_SIZE) -> Path:
    """Export a model to a single ONNX file with a dynamic batch size (input 'image', output 'logit')."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    example = (torch.randn(1, 3, input_size, input_size),)
    torch.onnx.export(
        model.eval().cpu(),
        example,
        str(onnx_path),
        input_names=["image"],
        output_names=["logit"],
        dynamo=True,
        dynamic_shapes=({0: "batch"},),
        external_data=False,  # keep the weights inside the .onnx file (one file to ship)
    )
    return onnx_path


def max_probability_difference(model: nn.Module, onnx_path: Path, images: torch.Tensor) -> float:
    """Largest difference in spoof probability between PyTorch and ONNX Runtime on the same images."""
    import onnxruntime as ort

    with torch.no_grad():
        torch_probs = torch.sigmoid(model.eval().cpu()(images.cpu())).numpy().ravel()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(None, {session.get_inputs()[0].name: images.cpu().numpy()})[0]
    return float(np.max(np.abs(torch_probs - sigmoid(onnx_logits.ravel()))))