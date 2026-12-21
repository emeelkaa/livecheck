"""Liveness model training: dataset, transforms, model builder and data loaders."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from livecheck import config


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
            pin_memory=torch.cuda.is_available(),
            drop_last=is_train,
        )
    return loaders


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
