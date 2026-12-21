"""CelebA-Spoof access, subject-wise splits, balanced subset and face crops."""

import bisect
import io
import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from livecheck import config

Box = tuple[int, int, int, int]  # x, y, width, height in pixels


# ---------------------------------------------------------------- reading the split archive


class MultiPartFile:
    """Treat split parts (.001, .002, ...) as one seekable file, reading only the bytes asked for."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = [str(p) for p in paths]
        self.sizes = [Path(p).stat().st_size for p in self.paths]
        self.starts = [0]
        for size in self.sizes[:-1]:
            self.starts.append(self.starts[-1] + size)
        self.total = sum(self.sizes)
        self.pos = 0
        self.handles: dict[int, io.BufferedReader] = {}

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.total + offset
        return self.pos

    def _open_part(self, index: int) -> io.BufferedReader:
        if index not in self.handles:
            self.handles[index] = open(self.paths[index], "rb")  # kept open for reuse; closed in close()
        return self.handles[index]

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.total - self.pos
        chunks = []
        while size > 0 and self.pos < self.total:
            index = bisect.bisect_right(self.starts, self.pos) - 1
            offset = self.pos - self.starts[index]
            n = min(size, self.sizes[index] - offset)
            part = self._open_part(index)
            part.seek(offset)
            data = part.read(n)
            chunks.append(data)
            self.pos += len(data)
            size -= len(data)
        return b"".join(chunks)

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles = {}


def open_dataset(parts_dir: Path) -> zipfile.ZipFile:
    """Open the CelebA-Spoof split zip as one archive (reads only its table of contents)."""
    parts = sorted(Path(parts_dir).glob(config.PART_GLOB))
    if not parts:
        raise FileNotFoundError(f"No '{config.PART_GLOB}' files in {parts_dir}")
    return zipfile.ZipFile(MultiPartFile(parts))


# ---------------------------------------------------------------- labels


def load_labels(archive: zipfile.ZipFile, json_name: str) -> pd.DataFrame:
    """Read one official label file into a table with one row per image."""
    raw = json.loads(archive.read(f"{config.LABEL_DIR}/{json_name}"))
    rows = []
    for rel_path, values in raw.items():
        _, official_split, subject, _, _ = rel_path.split("/")  # Data/<split>/<subject>/<live|spoof>/<file>
        rows.append(
            {
                "path": rel_path,
                "official_split": official_split,
                "subject": int(subject),
                "spoof_type": config.SPOOF_TYPES[values[40]],
                "illumination": config.ILLUMINATION[values[41]],
                "environment": config.ENVIRONMENT[values[42]],
                "is_spoof": values[43],
            }
        )
    return pd.DataFrame(rows)


def load_all_labels(archive: zipfile.ZipFile) -> pd.DataFrame:
    """Read the official train and test label files into one table."""
    tables = [load_labels(archive, name) for name in config.LABEL_FILES]
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- images, boxes, crops


def read_image(archive: zipfile.ZipFile, rel_path: str) -> Image.Image:
    """Read one dataset image from the zip as RGB."""
    data = archive.read(f"{config.ZIP_ROOT}/{rel_path}")
    return Image.open(io.BytesIO(data)).convert("RGB")


def scale_box(box: list[float], width: int, height: int) -> Box:
    """Convert a box from 224x224 coordinates to real pixel coordinates."""
    x, y, w, h = box[:4]
    scale_x = width / config.BOX_REFERENCE_SIZE
    scale_y = height / config.BOX_REFERENCE_SIZE
    return int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)


def read_box(archive: zipfile.ZipFile, rel_path: str, width: int, height: int) -> Box | None:
    """Return the face box of one image in real pixels, or None if the box is empty."""
    box_file = f"{config.ZIP_ROOT}/{rel_path.rsplit('.', 1)[0]}_BB.txt"
    values = [float(v) for v in archive.read(box_file).decode().split()]
    box = scale_box(values, width, height)
    if box[2] <= 0 or box[3] <= 0:
        return None
    return box


def crop_around_box(
    image: Image.Image,
    box: Box,
    scale: float = config.CROP_SCALE,
    size: int = config.CROP_SIZE,
) -> Image.Image:
    """Cut a square around the box (scale x its longer side), clipped to the image, resized to size x size."""
    x, y, w, h = box
    center_x, center_y = x + w / 2, y + h / 2
    half = max(w, h) * scale / 2
    left = max(0, int(center_x - half))
    top = max(0, int(center_y - half))
    right = min(image.width, int(center_x + half))
    bottom = min(image.height, int(center_y + half))
    return image.crop((left, top, right, bottom)).resize((size, size))


def crop_face(archive: zipfile.ZipFile, rel_path: str) -> tuple[Image.Image, bool]:
    """Return a square face crop and whether a valid box was found (else the whole image is used)."""
    image = read_image(archive, rel_path)
    box = read_box(archive, rel_path, image.width, image.height)
    if box is None:
        return image.resize((config.CROP_SIZE, config.CROP_SIZE)), False
    return crop_around_box(image, box), True


# ---------------------------------------------------------------- splits and subset


def assign_subject_splits(subjects: np.ndarray, fractions: dict[str, float], seed: int) -> dict[int, str]:
    """Shuffle subjects and give each one a split name, so no subject is in two splits."""
    shuffled = np.array(sorted(subjects))
    np.random.default_rng(seed).shuffle(shuffled)
    n_train = int(len(shuffled) * fractions["train"])
    n_val = int(len(shuffled) * fractions["val"])
    n_test = len(shuffled) - n_train - n_val
    split_names = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    return dict(zip(shuffled.tolist(), split_names, strict=True))


def sample_balanced(
    df: pd.DataFrame,
    fractions: dict[str, float],
    target_live: int,
    target_per_spoof_type: int,
    seed: int,
) -> pd.DataFrame:
    """Pick a fixed number of images per spoof type inside each split."""
    pieces = []
    for split_name, fraction in fractions.items():
        in_split = df[df["split"] == split_name]
        for spoof_type, group in in_split.groupby("spoof_type"):
            target = target_live if spoof_type == "live" else target_per_spoof_type
            n = min(len(group), round(target * fraction))
            pieces.append(group.sample(n=n, random_state=seed))
    return pd.concat(pieces, ignore_index=True)


def crop_paths(df: pd.DataFrame) -> list[str]:
    """Build a unique crop path per row, like 'train/2623_000000.jpg'."""
    return [
        f"{split}/{subject}_{Path(path).stem}.jpg"
        for split, subject, path in zip(df["split"], df["subject"], df["path"], strict=True)
    ]


def build_subset(labels: pd.DataFrame) -> pd.DataFrame:
    """Assign subject-wise splits, sample the balanced subset and add crop paths."""
    subject_to_split = assign_subject_splits(labels["subject"].unique(), config.SPLIT_FRACTIONS, config.SEED)
    labels = labels.assign(split=labels["subject"].map(subject_to_split))
    subset = sample_balanced(
        labels, config.SPLIT_FRACTIONS, config.TARGET_LIVE, config.TARGET_PER_SPOOF_TYPE, config.SEED
    )
    subset["crop_path"] = crop_paths(subset)
    return subset


# ---------------------------------------------------------------- writing crops


def write_chunk(archive: zipfile.ZipFile, chunk: pd.DataFrame, zip_path: Path) -> list[dict]:
    """Crop every image in a chunk into one zip (built locally, then copied to its destination)."""
    local_path = Path("/tmp") / zip_path.name
    records = []
    with zipfile.ZipFile(local_path, "w", compression=zipfile.ZIP_STORED) as out:
        for _, row in chunk.iterrows():
            face, found = crop_face(archive, row["path"])
            buffer = io.BytesIO()
            face.save(buffer, format="JPEG", quality=config.JPEG_QUALITY)
            out.writestr(row["crop_path"], buffer.getvalue())
            records.append({"crop_path": row["crop_path"], "box_found": found})
    shutil.copy(local_path, zip_path)
    local_path.unlink()
    return records


def crop_all(
    archive: zipfile.ZipFile, subset: pd.DataFrame, out_dir: Path, chunk_size: int = config.CHUNK_SIZE
) -> None:
    """Write all crops as numbered zips plus 'done' CSVs; finished chunks are skipped, so it can resume."""
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = [archive.getinfo(f"{config.ZIP_ROOT}/{p}").header_offset for p in subset["path"]]
    ordered = subset.assign(zip_offset=offsets).sort_values("zip_offset").reset_index(drop=True)
    n_chunks = math.ceil(len(ordered) / chunk_size)

    for i in tqdm(range(n_chunks), desc="chunks"):
        done_marker = out_dir / f"crops_{i:02d}.csv"
        if done_marker.exists():
            continue
        chunk = ordered.iloc[i * chunk_size : (i + 1) * chunk_size]
        records = write_chunk(archive, chunk, out_dir / f"crops_{i:02d}.zip")
        pd.DataFrame(records).to_csv(done_marker, index=False)


def verify_crops(subset: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Check the crop zips hold exactly the subset's crops; return the subset with a box_found column."""
    zip_names: list[str] = []
    for zip_path in sorted(out_dir.glob("crops_*.zip")):
        with zipfile.ZipFile(zip_path) as crops_zip:
            zip_names.extend(crops_zip.namelist())
    if len(zip_names) != len(set(zip_names)):
        raise ValueError("Duplicate crops found")
    if set(zip_names) != set(subset["crop_path"]):
        raise ValueError("Crop zips don't match the subset")

    box_info = pd.concat([pd.read_csv(p) for p in sorted(out_dir.glob("crops_*.csv"))], ignore_index=True)
    subset = subset.drop(columns=["box_found"], errors="ignore")
    return subset.merge(box_info, on="crop_path", how="left")


# ---------------------------------------------------------------- preparing crops for training


def extract_crops(zip_dir: Path, dest_dir: Path) -> int:
    """Copy each crop zip to local disk, unzip it into dest_dir, and return the number of files extracted."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    n_files = 0
    for zip_path in tqdm(sorted(zip_dir.glob("crops_*.zip")), desc="unzipping"):
        local_zip = dest_dir.parent / zip_path.name
        shutil.copy(zip_path, local_zip)
        with zipfile.ZipFile(local_zip) as crops_zip:
            crops_zip.extractall(dest_dir)
            n_files += len(crops_zip.namelist())
        local_zip.unlink()
    return n_files


def find_missing_crops(subset: pd.DataFrame, crops_dir: Path) -> list[str]:
    """Return the crop paths in the subset that don't exist in crops_dir."""
    return [p for p in subset["crop_path"] if not (crops_dir / p).exists()]