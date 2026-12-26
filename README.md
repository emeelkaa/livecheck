# LiveCheck

**Face liveness and verification service for KYC-style selfie checks.** One request in, one decision out: an OpenCV quality gate, a CNN that tells real faces from presentation attacks (prints, screens, masks), and face matching against a reference photo, served as a containerised FastAPI service on ONNX Runtime.

PyTorch · OpenCV · FastAPI · Docker · ONNX Runtime · MLflow · FAISS

> Portfolio project. All accuracy numbers are measured **within CelebA-Spoof** (subject-disjoint splits); generalisation to other datasets and real devices is not established. This is a production-style service, not a production system.

| | Result |
|---|---|
| Liveness (MobileNetV3, test set) | **ACER 0.94%** (APCER 0.83%, BPCER 1.06%), AUC 0.9996 |
| Worst attack type | tablet replay, APCER 3.3% |
| Service latency, CPU | **57 ms** median per `/verify` request (Docker, Intel Mac) |
| ONNX Runtime vs PyTorch | **3.0× faster** liveness inference (batch 1, same CPU) |
| ONNX vs PyTorch outputs | max difference 4 × 10⁻⁶ in spoof probability |

---

## How it works

```mermaid
flowchart LR
    A[Selfie upload<br/>JPEG/PNG, max 5 MB] --> B[Decode + validate]
    B --> C[YuNet face detection<br/>on a copy, max 640 px]
    C --> D{Quality gate<br/>one face, size, sharpness,<br/>brightness}
    D -- fails --> R1[retake + reasons]
    D -- passes --> E[Square crop 1.5x face<br/>MobileNetV3 liveness<br/>ONNX Runtime]
    E --> F{Reference photo?}
    F -- yes --> G[SFace embeddings<br/>cosine similarity]
    F -- no --> H[Decision]
    G --> H
    H --> R2[accept / reject + reasons<br/>scores, per-step timings]
```

`POST /verify` returns:

```json
{
  "decision": "accept",
  "reasons": [],
  "quality": {"passed": true, "n_faces": 1, "face_size": 841, "sharpness": 340.8, "brightness": 116.7, "...": "..."},
  "liveness": {"spoof_probability": 0.0002, "live_score": 0.9998, "is_live": true, "threshold": 0.0362},
  "match": {"similarity": 0.593, "is_match": true, "threshold": 0.363},
  "timings_ms": {"quality": 34.0, "liveness": 53.8, "match": 170.4, "total": 258.3}
}
```

Decisions: **retake** when the photo is unusable (no face, several faces, face too small, blurry, too dark or bright, no face in the reference photo); **reject** when a spoof is suspected or the faces don't match; **accept** otherwise. Every reason is listed.

Endpoints: `GET /health`, `POST /quality`, `POST /liveness`, `POST /match`, `POST /verify`. Interactive docs at `/docs`.

---

## Quick start

**Docker** (CPU only; the build downloads all three models and verifies their checksums):

```bash
docker build -t livecheck .
docker run --rm -p 8000:8000 livecheck
curl -F "file=@selfie.jpg;type=image/jpeg" localhost:8000/verify
curl -F "file=@selfie.jpg;type=image/jpeg" -F "reference=@id_photo.jpg;type=image/jpeg" localhost:8000/verify
```

**Locally** (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[service,dev]"
./scripts/download_models.sh
uvicorn service.main:app --port 8000
```

Tests and lint: `pytest` and `ruff check .` The API tests use small fake models and generated images, so they need no model files and no real faces.

---

## Data

**CelebA-Spoof** ([Zhang et al., ECCV 2020](https://github.com/ZhangYuanhan-AI/CelebA-Spoof)): face anti-spoofing images with spoof type, illumination and environment labels. The available release holds 561,575 images (the paper reports 625,537).

- **Read without extracting.** The dataset is one 77 GB zip in 74 parts on Google Drive. A small seekable reader joins the parts so `zipfile` reads only the table of contents and the chosen images; no full download.
- **Own subject-wise split, 70 / 15 / 15.** The official split had 3 subjects in both train and test, so every subject is assigned to exactly one split (6,435 / 1,378 / 1,380 subjects).
- **Balanced subset of 24,000 images:** 12,000 live and 1,200 per spoof type (photo, poster, A4 print, face mask, upper-body mask, region mask, PC screen, tablet, phone, 3D mask), with the same mix in every split. Test set: 1,800 live, 1,800 spoof (180 per type).
- **Face crops** from the dataset's face boxes: a square 1.5× the face (keeping screen borders and paper edges in view), resized to 224 × 224.

## Training

ImageNet-pretrained **MobileNetV3-Large** and **ResNet-18**, fine-tuned end to end on a free Colab T4: 10 epochs, AdamW (lr 1e-4, weight decay 1e-4), cosine decay, mixed precision, mild augmentation (small crop, flip, ±10% brightness/contrast; no strong colour changes, since colour and texture separate prints and screens from skin). Checkpoints are saved to Drive every epoch, so training resumes after a Colab reset.

Every run is tracked in **MLflow**: parameters, per-epoch metrics, checkpoints, test metrics, per-attack tables and the ONNX file in one run per model.

![Validation AUC per epoch, from MLflow](docs/mlflow_val_auc.png)

*Both backbones exceed validation AUC 0.999 within 1–2 epochs (note the zoomed axis, 0.9990–0.9998); MobileNetV3 plateaus earlier.*

---

## Results

### Liveness (test set, ISO/IEC 30107-3 metrics)

The threshold is chosen on the validation set at the equal error rate and applied once to the test set. Spoof is the positive class. Chance level: AUC 0.5, ACER 50%.

| Model | AUC | APCER | BPCER | **ACER** | APCER_max (worst attack) | Params | CPU latency (ONNX) |
|---|---|---|---|---|---|---|---|
| **MobileNetV3-Large** | 0.9996 | 0.83% | 1.06% | **0.94%** | 3.3% (tablet) | 4.2M | 15 ms |
| ResNet-18 | 0.9990 | 1.11% | 1.33% | 1.22% | 5.6% (PC screen) | 11.2M | 69 ms |

**APCER** = attacks accepted as live; **BPCER** = real faces rejected; **ACER** = their mean; **APCER_max** = APCER of the worst attack type. MobileNetV3 is served: equal or better accuracy (per-attack confidence intervals overlap) at 4.5× lower latency.

**Per attack type** (MobileNetV3, 95% Wilson intervals; 180 test images per attack type, so intervals are wide):

| Type | Errors | Rate | 95% CI |
|---|---|---|---|
| tablet (pad) | 6 / 180 | 3.3% | 1.5–7.1% |
| A4 print | 4 / 180 | 2.2% | 0.9–5.6% |
| PC screen | 2 / 180 | 1.1% | 0.3–4.0% |
| photo, phone, face mask | 1 / 180 each | 0.6% | 0.1–3.1% |
| poster, 3D mask, region mask, upper-body mask | 0 / 180 each | 0% | 0–2.1% |
| live (BPCER) | 19 / 1,800 | 1.06% | 0.7–1.6% |

**Lighting and environment** (APCER on attacks): normal 0.7%, strong 1.1%, dark 1.1%, back light 0.6%; indoor 1.1%, outdoor 0 / 423. No significant difference between lighting conditions (all intervals overlap).

![Spoof probability per test image, by attack type](docs/score_distributions.png)

*Each dot is one test image (red: wrong decision), on a logit axis so scores near 0 and 1 stay readable.*

### Failure analysis

Notebook: [`notebooks/08_failures.ipynb`](notebooks/08_failures.ipynb). Dataset images are inspected in Colab only and not reproduced here.

- **Missed attacks lack context cues.** All 15 missed attacks are indoor; 10 are tablet replays or A4 prints. In the most confident misses the crop contains *only the reproduced face*: no screen bezel, paper edge or hands, and high-quality replays show no visible moiré or glare. The model leans on such context and artefact cues; a clean, tightly framed reproduction passes.
- **Some "false rejections" are label noise.** CelebA-Spoof's "live" images are web photos, and some are themselves reproductions: the most confident rejection shows a handwritten autograph (a photo of a signed print); others show halftone or scan texture, faded print colours, or a frame-like edge. Sunglasses and heavy blur account for others.
- **What would help:** a larger crop for more context, texture or frequency features for moiré, and for a real KYC flow active liveness (blink or head-turn challenge) or depth, since a single photo cannot separate a perfect flat reproduction from a face.

**Own-camera check.** A real phone selfie scored spoof probability 0.0002 (accept); a phone photo of the same selfie on a laptop screen scored 1.0 (reject). One example of each; a fuller spot check is below.

<!-- SPOT CHECK: paste the table from `python scripts/spot_check.py ~/Desktop/spot_check` here (Day 6). -->

### Quality gate

OpenCV only, on the largest face found by **YuNet**. Thresholds are calibrated on the live training crops so that each check rejects about 1% of real faces: sharpness (variance of the Laplacian) ≥ 20, mean brightness 57–190, and exactly one face. The minimum face size, 80 px, follows from the model input: the liveness crop is 1.5× the face, so a smaller face would need more than 1.9× upscaling to 224 px.

On the validation set the gate asks **3.7% of real users to retake** and already stops **12.6% of attacks** before the liveness model (mostly blurry or dark re-captures). Photos larger than 640 px are scaled down for detection, since YuNet misses very large faces such as those in close-up phone selfies; measurements and crops use the original resolution.

### Face matching

**SFace** (OpenCV Zoo), 128-d embeddings compared by cosine similarity; no training. Checked on 11,962 live CelebA-Spoof crops: 3,415 same-person and 34,150 different-person pairs.

| Threshold | False match rate | False non-match rate |
|---|---|---|
| 0.363 (OpenCV's published value, used) | 0.15% | 12.5% |
| 0.373 (FMR ≤ 0.1% on this data) | 0.10% | 13.4% |

ROC-AUC 0.981. **FAISS** gallery search (exact inner product over unit vectors): rank-1 identification 82.7% over 3,415 people. Much weaker than SFace's 99.6% on LFW: these crops span years, makeup and pose, the face is often only about 150 px, and SFace is a small model. The published threshold is kept, because the stricter one was tuned on this same data.

### Latency

**Model only, PyTorch vs ONNX Runtime** (Colab CPU runtime, 2 threads for both engines, median of 100 runs after 10 warm-up runs):

| Model | Batch | PyTorch | ONNX Runtime | Speed-up |
|---|---|---|---|---|
| MobileNetV3-Large | 1 | 46.5 ms | **15.2 ms** | **3.05×** |
| MobileNetV3-Large | 8 | 217.9 ms | 110.5 ms | 1.97× |
| ResNet-18 | 1 | 101.2 ms | 68.9 ms | 1.47× |
| ResNet-18 | 8 | 745.1 ms | 574.1 ms | 1.30× |

**Whole service in Docker** (Intel Mac, Docker Desktop; 50 requests with a 7-megapixel selfie after warm-up; `scripts/benchmark_api.py`):

| Step | p50 | p95 |
|---|---|---|
| Quality gate | 18.6 ms | 23.7 ms |
| Liveness | 38.6 ms | 49.0 ms |
| **Total in the service** | **57.4 ms** | **71.4 ms** |
| Whole request (client side) | 126 ms | 161 ms |

The client-side time also includes uploading and decoding the 7 MP photo, which is outside `timings_ms`.

### Serving checks

- **ONNX matches PyTorch:** max spoof-probability difference 4 × 10⁻⁶ on 256 real validation crops (tolerance 10⁻⁴), checked by a test and in [`06_export`](notebooks/06_export.ipynb). The service's NumPy preprocessing is tested against the training transform.
- **Same result on two operating systems:** the same selfie gives spoof probability 0.00023466104175895452 on macOS and in the Linux container, to the last digit (pinned dependency versions).
- **Image:** 242 MB compressed (894 MB on disk), no PyTorch; runs as a non-root user with a health check.
- **Thread safety:** OpenCV's detector and embedder are locked per call, since FastAPI serves requests in parallel threads.

---

## Repository

```
livecheck/
├── src/livecheck/
│   ├── config.py       constants and Drive paths (one place)
│   ├── data.py         split-zip reader, labels, subject-wise split, crops
│   ├── crops.py        square face crop (shared with the service)
│   ├── train.py        dataset, model builder, resumable training loop
│   ├── tracking.py     MLflow tracker (SQLite on local disk, backed up to Drive)
│   ├── metrics.py      APCER / BPCER / ACER, Wilson intervals, FMR / FNMR
│   ├── quality.py      YuNet detection + OpenCV quality gate
│   ├── liveness.py     ONNX Runtime inference (no PyTorch)
│   ├── matching.py     SFace embeddings, FAISS gallery
│   ├── pipeline.py     quality → liveness → match → decision
│   ├── export.py       ONNX export + equivalence check
│   ├── benchmark.py    latency measurement
│   ├── reporting.py    failure lists and score figures
│   └── spotcheck.py    own-photo spot check
├── service/            FastAPI app (main.py) and Pydantic schemas
├── notebooks/          01_data → 08_failures (Colab; logic lives in src/)
├── scripts/            model download (with checksums), API benchmark, spot check
├── tests/              pytest
├── Dockerfile          two-stage, CPU only
└── requirements-service.txt   pinned versions for the image
```

| Notebook | What it does |
|---|---|
| `01_data` | read the split zip, labels, subject-wise split, balanced subset, crops |
| `02_train` | train both backbones with MLflow tracking |
| `03_evaluate` | threshold on validation, test metrics, per-group tables |
| `04_quality` | calibrate the quality thresholds |
| `05_matching` | check SFace: FMR / FNMR, FAISS rank-1 |
| `06_export` | ONNX export and equivalence with PyTorch |
| `07_benchmark` | CPU latency, PyTorch vs ONNX Runtime |
| `08_failures` | failure analysis and score figure |

---

## Limitations

- **Within-dataset only.** All liveness numbers are within CelebA-Spoof. Cross-dataset generalisation is the known hard problem in face anti-spoofing and is not solved here.
- **Dataset shortcut.** CelebA-Spoof's live images are web photos while its attacks are phone captures, so part of what the model learns may be "web photo vs phone capture". A small own-camera check is encouraging but not proof.
- **Passive, single-frame liveness.** Clean, tightly framed replays without visible borders are the weak spot (see failure analysis). A real KYC flow would add active liveness or depth.
- **Training-crop vs serving-crop mismatch.** Training crops come from the dataset's face boxes; the service uses YuNet boxes, which are framed slightly differently.
- **One training seed.** Variance across training runs was not measured; the 95% intervals reflect test-set size only.
- **Face matching is weak on these crops** (FNMR 12.5% at the published threshold); a stronger embedding model with a commercial-friendly licence would be the next step.
- **Small per-attack test sets** (180 images), so per-type rates have intervals several points wide.

## Privacy

Only a public research dataset is used, under its terms; no scraped faces. No dataset images are committed to this repository or shown in this README; figures show scores only. Own photos used for testing are read locally and never saved by the scripts. The service keeps no images: uploads are processed in memory and discarded.

## Licences and credits

- **CelebA-Spoof:** Zhang, Yin, Li, Yin, Yan, Shao, Liu. *CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations.* ECCV 2020. Available for non-commercial research purposes only; used here accordingly.
- **YuNet** face detector, [OpenCV Zoo](https://github.com/opencv/opencv_zoo): MIT licence.
- **SFace** face recogniser, OpenCV Zoo: Apache-2.0 licence.
- **MobileNetV3 / ResNet-18** ImageNet weights: torchvision.
- **Liveness model** (`v0.1.0` release asset): trained within CelebA-Spoof by this project; for research and portfolio use, following the dataset's terms.
