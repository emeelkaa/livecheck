"""Liveness model training: dataset, transforms, model builder, data loaders and a resumable training loop."""

import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm.auto import tqdm

from livecheck import config, metrics

if TYPE_CHECKING:  # imported only for type hints, so training works without MLflow installed
    from livecheck.tracking import MlflowTracker


class CropDataset(Dataset):
    """Face crops read from local disk, labelled live (0) or spoof (1)."""

    def __init__(self, table: pd.DataFrame, crops_dir: Path, transform: Callable) -> None:
        self.paths = [crops_dir / p for p in table["crop_path"]]
        self.labels = table["is_spoof"].astype("float32").tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), torch.tensor(self.labels[index])


def build_transforms(train: bool) -> transforms.Compose:
    """Image → normalised tensor; training adds mild, label-safe augmentation."""
    to_tensor = [transforms.ToTensor(), transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    if not train:
        return transforms.Compose([transforms.Resize((config.INPUT_SIZE, config.INPUT_SIZE)), *to_tensor])
    augment = [
        transforms.RandomResizedCrop(config.INPUT_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ]
    return transforms.Compose([*augment, *to_tensor])


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """An ImageNet-pretrained backbone with one output logit (higher = more likely spoof)."""
    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
        return model
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    raise ValueError(f"Unknown model '{name}', expected one of {config.MODEL_NAMES}")


def build_loaders(
    subset: pd.DataFrame,
    crops_dir: Path,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> dict[str, DataLoader]:
    """One DataLoader per split; only the train loader shuffles and augments."""
    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        dataset = CropDataset(subset[subset["split"] == split], crops_dir, build_transforms(train=is_train))
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,  # reuse workers across epochs instead of re-forking them
            pin_memory=torch.cuda.is_available(),
            drop_last=is_train,
        )
    return loaders


def load_model(model_name: str, weights_path: Path, device: torch.device) -> nn.Module:
    """Rebuild a model and load trained weights (e.g. best.pt), ready for inference."""
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- training loop


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """Run one pass over the training data and return the mean loss."""
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss, n_images = 0.0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images).squeeze(1)
            loss = loss_fn(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        n_images += len(labels)
    return total_loss / n_images


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Spoof probability (sigmoid of the logit) for every image in the loader, in loader order."""
    model.eval()
    scores = []
    for images, _ in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True)).squeeze(1)
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(scores)


def _save_atomically(obj: object, path: Path) -> None:
    """Save to a temporary file first, so a crash mid-save never leaves a broken checkpoint."""
    tmp_path = path.with_suffix(".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def fit(
    model_name: str,
    loaders: dict[str, DataLoader],
    run_dir: Path,
    epochs: int = config.EPOCHS,
    learning_rate: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    seed: int = config.SEED,
    pretrained: bool = True,
    device: torch.device | None = None,
    tracker: "MlflowTracker | None" = None,
) -> pd.DataFrame:
    """Train one model, checkpointing every epoch to run_dir; resumes from run_dir/last.pt if it exists.

    Saves best.pt (weights with the highest validation AUC), last.pt (full state for resuming)
    and history.csv (one row per epoch). With a tracker, parameters and per-epoch metrics go to MLflow
    (a resumed run continues the same MLflow run), and best.pt and history.csv are logged as artifacts.
    Returns the history.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    model = build_model(model_name, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history: list[dict] = []
    start_epoch, best_auc, mlflow_run_id = 0, -1.0, None
    last_path = run_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_auc, history = state["epoch"] + 1, state["best_auc"], state["history"]
        mlflow_run_id = state.get("mlflow_run_id")
        print(f"Resuming {model_name} from epoch {start_epoch} (best val AUC so far {best_auc:.4f})")

    if tracker is not None:
        params = {
            "model": model_name,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": loaders["train"].batch_size,
            "seed": seed,
            "pretrained": pretrained,
            "input_size": config.INPUT_SIZE,
            "n_train": len(loaders["train"].dataset),
            "n_val": len(loaders["val"].dataset),
        }
        mlflow_run_id = tracker.start_run(run_dir.name, params, run_id=mlflow_run_id)

    val_labels = np.array(loaders["val"].dataset.labels)
    for epoch in range(start_epoch, epochs):
        started = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scaler, device)
        val = metrics.summarize(val_labels, predict(model, loaders["val"], device), threshold=0.5)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auc": val["auc"],
            "val_acer_at_0.5": val["acer"],
            "learning_rate": scheduler.get_last_lr()[0],
            "seconds": time.time() - started,
        }
        scheduler.step()
        history.append(row)

        if val["auc"] > best_auc:
            best_auc = val["auc"]
            _save_atomically(model.state_dict(), run_dir / "best.pt")
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_auc": best_auc,
            "history": history,
            "mlflow_run_id": mlflow_run_id,
        }
        _save_atomically(state, last_path)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if tracker is not None:
            tracker.log_metrics(mlflow_run_id, {k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        print(
            f"{model_name} epoch {epoch + 1}/{epochs}: loss {train_loss:.4f}, "
            f"val AUC {val['auc']:.4f}, val ACER@0.5 {val['acer']:.4f}, {row['seconds']:.0f}s"
        )

    if tracker is not None:
        tracker.log_artifact(mlflow_run_id, run_dir / "best.pt")
        tracker.log_artifact(mlflow_run_id, run_dir / "history.csv")
        tracker.end_run(mlflow_run_id)
    return pd.DataFrame(history)


def read_mlflow_run_id(run_dir: Path) -> str | None:
    """The MLflow run ID stored in a run's last.pt, if it was trained with a tracker."""
    state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    return state.get("mlflow_run_id")


def score_split(
    model: nn.Module,
    subset: pd.DataFrame,
    crops_dir: Path,
    split: str,
    device: torch.device,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> pd.DataFrame:
    """Rows of one split with a 'score' column added (spoof probability)."""
    table = subset[subset["split"] == split].reset_index(drop=True)
    dataset = CropDataset(table, crops_dir, build_transforms(train=False))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return table.assign(score=predict(model, loader, device))