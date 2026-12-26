"""All constants and paths for LiveCheck."""

from dataclasses import dataclass
from pathlib import Path

# Reproducibility
SEED = 42

# Subject-wise split
SPLIT_FRACTIONS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}

# Balanced subset size, all splits together
TARGET_LIVE = 12_000
TARGET_PER_SPOOF_TYPE = 1_200

# Face crops
BOX_REFERENCE_SIZE = 224  # CelebA-Spoof boxes are given on a 224x224 version of each image
CROP_SCALE = 1.5          # crop side = 1.5 x the longer side of the face box
CROP_SIZE = 224           # output crop size in pixels
JPEG_QUALITY = 95
CHUNK_SIZE = 2_000        # crops per output zip

# Liveness model training
MODEL_NAMES = ("mobilenet_v3_large", "resnet18")  # ImageNet-pretrained backbones to compare
INPUT_SIZE = 224  # model input side in pixels
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 64
NUM_WORKERS = 2  # Colab gives 2 CPU cores
EPOCHS = 10
LEARNING_RATE = 1e-4  # AdamW, cosine decay to zero over EPOCHS
WEIGHT_DECAY = 1e-4
MLFLOW_EXPERIMENT = "livecheck-liveness"

# Liveness model served by the API (chosen in notebooks/03_evaluate)
LIVENESS_MODEL = "mobilenet_v3_large"
LIVENESS_ONNX = "liveness_mobilenet_v3_large.onnx"
LIVENESS_THRESHOLD = 0.0362  # spoof probability; equal error rate point on the validation set
ONNX_TOLERANCE = 1e-4  # max allowed difference in spoof probability between PyTorch and ONNX Runtime

# Quality gate (applied to the largest detected face)
FACE_DETECTOR_MODEL = "face_detection_yunet_2023mar.onnx"  # OpenCV Zoo YuNet face detector
FACE_DETECTOR_SCORE = 0.8  # minimum detector confidence for a face
DETECTION_MAX_SIDE = 640  # detect on a copy no larger than this (YuNet is made for faces up to ~300 px)
QUALITY_REGION_SIZE = 224  # face region is resized to this side before measuring sharpness
MIN_FACE_SIZE = 80  # pixels, shorter side of the face box
MIN_SHARPNESS = 20.0  # 1st percentile of live training crops (notebooks/04_quality)
MIN_BRIGHTNESS = 57.0  # 0.5th percentile of live training crops, mean grey level 0-255
MAX_BRIGHTNESS = 190.0  # 99.5th percentile of live training crops

# Face matching
FACE_EMBEDDER_MODEL = "face_recognition_sface_2021dec.onnx"  # OpenCV Zoo SFace, Apache-2.0
EMBEDDING_DIM = 128
MATCH_THRESHOLD = 0.363  # cosine similarity; OpenCV's published SFace threshold (99.60% on LFW)
IMPOSTORS_PER_GENUINE = 10  # verification check: random different-person pairs per same-person pair
TARGET_FMR = 0.001  # KYC-style operating point: at most 1 false match in 1,000 impostor attempts

# API
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB per image
ALLOWED_CONTENT_TYPES = ("image/jpeg", "image/png")
MODELS_DIR_ENV = "LIVECHECK_MODELS_DIR"  # environment variable with the folder of ONNX models
DEFAULT_MODELS_DIR = "models"

# Latency benchmark
BENCHMARK_WARMUP = 10  # untimed runs first (the first runs include one-off setup work)
BENCHMARK_RUNS = 100  # timed runs per setting
BENCHMARK_THREADS = 2  # same CPU thread count for PyTorch and ONNX Runtime (Colab's CPU has 2 cores)
BENCHMARK_BATCH_SIZES = (1, 8)

# Layout of the CelebA-Spoof archive
PART_GLOB = "CelebA_Spoof.zip.*"
ZIP_ROOT = "CelebA_Spoof"
LABEL_DIR = f"{ZIP_ROOT}/metas/intra_test"
LABEL_FILES = ("train_label.json", "test_label.json")

# Label codes (indices 40, 41, 42 of each label vector)
SPOOF_TYPES: dict[int, str] = {
    0: "live",
    1: "photo",
    2: "poster",
    3: "a4",
    4: "face_mask",
    5: "upper_body_mask",
    6: "region_mask",
    7: "pc",
    8: "pad",
    9: "phone",
    10: "3d_mask",
}
ILLUMINATION: dict[int, str] = {0: "live", 1: "normal", 2: "strong", 3: "back", 4: "dark"}
ENVIRONMENT: dict[int, str] = {0: "live", 1: "indoor", 2: "outdoor"}


@dataclass(frozen=True)
class ProjectPaths:
    """Paths on Google Drive, as mounted in Colab."""

    drive_root: Path = Path("/content/drive/MyDrive")
    local_root: Path = Path("/content/local")  # fast Colab disk; wiped when the runtime resets

    @property
    def dataset_parts_dir(self) -> Path:
        """Shortcut folder with the 74 CelebA-Spoof zip parts."""
        return self.drive_root / "CelebA-Spoof-zips"

    @property
    def output_dir(self) -> Path:
        """Folder for everything this project produces."""
        return self.drive_root / "livecheck"

    @property
    def splits_csv(self) -> Path:
        """Table of the balanced subset with splits and crop paths."""
        return self.output_dir / "splits.csv"

    @property
    def crops_zip_dir(self) -> Path:
        """Folder with the face-crop zips and their 'done' CSVs."""
        return self.output_dir / "crops"

    @property
    def local_crops_dir(self) -> Path:
        """Unzipped crops on local disk, used for training."""
        return self.local_root / "crops"

    @property
    def runs_dir(self) -> Path:
        """One folder per training run (checkpoints and history), kept on Drive so runs survive resets."""
        return self.output_dir / "runs"

    @property
    def results_dir(self) -> Path:
        """Evaluation tables (CSV) for the README."""
        return self.output_dir / "results"

    @property
    def mlflow_local_db(self) -> Path:
        """MLflow's SQLite database on local disk (SQLite is unreliable on Drive's network drive)."""
        return self.local_root / "mlflow" / "mlflow.db"

    @property
    def mlflow_backup_db(self) -> Path:
        """Copy of the MLflow database on Drive, refreshed after every write."""
        return self.output_dir / "mlflow" / "mlflow.db"

    @property
    def mlflow_artifacts_dir(self) -> Path:
        """MLflow artifacts (checkpoints, tables), written straight to Drive."""
        return self.output_dir / "mlflow" / "artifacts"

    @property
    def models_dir(self) -> Path:
        """Exported models (ONNX) for the service."""
        return self.output_dir / "models"