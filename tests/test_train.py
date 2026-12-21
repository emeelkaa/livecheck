"""Tests for livecheck.train (skipped where PyTorch isn't installed, e.g. on an Intel Mac)."""

from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from livecheck import config  # noqa: E402
from livecheck.train import CropDataset, build_model, build_transforms  # noqa: E402


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_build_model_outputs_one_logit_per_image(name: str) -> None:
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, config.INPUT_SIZE, config.INPUT_SIZE))
    assert logits.shape == (2, 1)


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        build_model("vgg16", pretrained=False)


def test_crop_dataset_returns_normalised_tensor_and_label(tmp_path: Path) -> None:
    Image.new("RGB", (224, 224), color=(120, 80, 60)).save(tmp_path / "a.jpg")
    table = pd.DataFrame({"crop_path": ["a.jpg"], "is_spoof": [1]})
    dataset = CropDataset(table, tmp_path, build_transforms(train=True))
    image, label = dataset[0]
    assert image.shape == (3, config.INPUT_SIZE, config.INPUT_SIZE)
    assert label.item() == 1.0
