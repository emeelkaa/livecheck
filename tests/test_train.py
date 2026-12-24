"""Tests for livecheck.train (skipped where PyTorch isn't installed, e.g. on an Intel Mac)."""

from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from livecheck import config  # noqa: E402
from livecheck.train import (  # noqa: E402
    CropDataset,
    build_loaders,
    build_model,
    build_transforms,
    fit,
    load_model,
    read_mlflow_run_id,
    score_split,
)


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


def test_fit_saves_checkpoints_and_resumes(tmp_path: Path) -> None:
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    rows = []
    for split in ("train", "val", "test"):
        for i in range(4):
            name = f"{split}_{i}.jpg"
            Image.new("RGB", (32, 32), color=(i * 60, 80, 60)).save(crops_dir / name)
            rows.append({"crop_path": name, "split": split, "is_spoof": i % 2})
    loaders = build_loaders(pd.DataFrame(rows), crops_dir, batch_size=2, num_workers=0)
    run_dir = tmp_path / "run"

    history = fit("resnet18", loaders, run_dir, epochs=1, pretrained=False, device=torch.device("cpu"))
    assert len(history) == 1
    assert {p.name for p in run_dir.iterdir()} == {"best.pt", "last.pt", "history.csv"}

    history = fit("resnet18", loaders, run_dir, epochs=2, pretrained=False, device=torch.device("cpu"))
    assert history["epoch"].tolist() == [0, 1]

    model = load_model("resnet18", run_dir / "best.pt", torch.device("cpu"))
    scored = score_split(model, pd.DataFrame(rows), crops_dir, "test", torch.device("cpu"), num_workers=0)
    assert len(scored) == 4 and scored["score"].between(0, 1).all()


def test_fit_logs_to_mlflow_and_resumes_the_same_run(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    from livecheck.tracking import MlflowTracker

    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    rows = []
    for split in ("train", "val", "test"):
        for i in range(4):
            name = f"{split}_{i}.jpg"
            Image.new("RGB", (32, 32), color=(i * 60, 80, 60)).save(crops_dir / name)
            rows.append({"crop_path": name, "split": split, "is_spoof": i % 2})
    loaders = build_loaders(pd.DataFrame(rows), crops_dir, batch_size=2, num_workers=0)
    tracker = MlflowTracker("test", tmp_path / "mlflow.db", tmp_path / "artifacts")
    run_dir = tmp_path / "run"

    fit("resnet18", loaders, run_dir, epochs=1, pretrained=False, device=torch.device("cpu"), tracker=tracker)
    run_id = read_mlflow_run_id(run_dir)
    fit("resnet18", loaders, run_dir, epochs=2, pretrained=False, device=torch.device("cpu"), tracker=tracker)

    assert read_mlflow_run_id(run_dir) == run_id
    assert len(tracker.client.get_metric_history(run_id, "val_auc")) == 2
    assert {a.path for a in tracker.client.list_artifacts(run_id)} == {"best.pt", "history.csv"}
