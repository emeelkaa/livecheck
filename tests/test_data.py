"""Tests for livecheck.data"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from livecheck import config
from livecheck.data import (
    MultiPartFile,
    assign_subject_splits,
    crop_around_box,
    crop_paths,
    extract_crops,
    find_missing_crops,
    sample_balanced,
    scale_box,
)


def test_scale_box_converts_224_coordinates_to_pixels() -> None:
    assert scale_box([112, 56, 22.4, 44.8, 0.99], width=448, height=224) == (224, 56, 44, 44)


def test_crop_around_box_returns_square_of_requested_size() -> None:
    image = Image.new("RGB", (500, 400))
    crop = crop_around_box(image, (200, 150, 100, 120), scale=1.5, size=224)
    assert crop.size == (224, 224)


def test_crop_around_box_handles_box_at_image_edge() -> None:
    image = Image.new("RGB", (100, 100))
    crop = crop_around_box(image, (0, 0, 50, 50), scale=2.0, size=64)
    assert crop.size == (64, 64)


def test_assign_subject_splits_is_disjoint_complete_and_repeatable() -> None:
    subjects = np.arange(1000)
    mapping = assign_subject_splits(subjects, config.SPLIT_FRACTIONS, seed=0)
    assert set(mapping) == set(subjects.tolist())
    counts = pd.Series(mapping).value_counts()
    assert counts["train"] == 700 and counts["val"] == 150 and counts["test"] == 150
    assert mapping == assign_subject_splits(subjects[::-1], config.SPLIT_FRACTIONS, seed=0)


def test_sample_balanced_takes_quota_per_split_and_type() -> None:
    rows = [
        {"split": split, "spoof_type": spoof_type, "path": f"{split}/{spoof_type}/{i}"}
        for split in ("train", "val", "test")
        for spoof_type in ("live", "photo")
        for i in range(100)
    ]
    df = pd.DataFrame(rows)
    subset = sample_balanced(df, config.SPLIT_FRACTIONS, target_live=100, target_per_spoof_type=20, seed=0)
    counts = subset.groupby(["split", "spoof_type"]).size()
    assert counts[("train", "live")] == 70 and counts[("train", "photo")] == 14
    assert counts[("test", "live")] == 15 and counts[("test", "photo")] == 3


def test_crop_paths_are_unique_and_include_split() -> None:
    df = pd.DataFrame(
        {"split": ["train", "test"], "subject": [1, 2], "path": ["Data/train/1/live/5.jpg", "Data/test/2/spoof/5.png"]}
    )
    assert crop_paths(df) == ["train/1_5.jpg", "test/2_5.jpg"]


def test_multipart_file_reads_a_zip_split_into_parts(tmp_path: Path) -> None:
    whole = tmp_path / "whole.zip"
    with zipfile.ZipFile(whole, "w") as archive:
        archive.writestr("a.txt", "hello " * 200)
        archive.writestr("b.txt", "world " * 200)

    data = whole.read_bytes()
    part_size = len(data) // 3 + 1
    parts = []
    for i in range(3):
        part = tmp_path / f"whole.zip.{i + 1:03d}"
        part.write_bytes(data[i * part_size : (i + 1) * part_size])
        parts.append(part)

    with zipfile.ZipFile(MultiPartFile(parts)) as archive:
        assert archive.namelist() == ["a.txt", "b.txt"]
        assert archive.read("b.txt") == b"world " * 200


def test_extract_crops_unzips_every_chunk_and_reports_missing(tmp_path: Path) -> None:
    zip_dir = tmp_path / "drive"
    zip_dir.mkdir()
    for i, name in enumerate(["train/1_a.jpg", "test/2_b.jpg"]):
        with zipfile.ZipFile(zip_dir / f"crops_{i:02d}.zip", "w") as crops_zip:
            crops_zip.writestr(name, b"jpeg bytes")

    dest_dir = tmp_path / "local" / "crops"
    assert extract_crops(zip_dir, dest_dir) == 2
    assert (dest_dir / "train" / "1_a.jpg").exists()
    assert list((tmp_path / "local").glob("*.zip")) == []

    subset = pd.DataFrame({"crop_path": ["train/1_a.jpg", "test/2_b.jpg", "val/3_c.jpg"]})
    assert find_missing_crops(subset, dest_dir) == ["val/3_c.jpg"]
