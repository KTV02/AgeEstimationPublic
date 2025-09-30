# Gait Module — Multimodal Age Estimation (README)

> End-to-end pipeline for estimating age from **gait** using four submodalities:
> **GMFlow** (masked optical flow), **Silhouette**, **DensePose** (semantic part
> segmentation), and **AlphaPose** (2D keypoints). The system is containerized
> into four services and a top-level gait service that orchestrates inference
> and fusion.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Repositories & Directories](#repositories--directories)
- [Containers](#containers)
  - [1) `gait-age` (orchestrator & fusion)](#1-gait-age-orchestrator--fusion)
  - [2) `gmyolo` (GMFlow + Silhouette)](#2-gmyolo-gmflow--silhouette)
  - [3) `densepose` (semantic body parts)](#3-densepose-semantic-body-parts)
  - [4) `alphapose` (2D keypoints + vis)](#4-alphapose-2d-keypoints--vis)
- [Data Conventions](#data-conventions)
- [Build & Run](#build--run)
  - [Docker images](#docker-images)
  - [Create a shared Docker network](#create-a-shared-docker-network)
  - [Run the containers](#run-the-containers)
- [HTTP APIs & cURL](#http-apis--curl)
  - [Top-level: `gait-age`](#top-level-gait-age)
  - [`gmyolo`](#gmyolo)
  - [`densepose`](#densepose)
  - [`alphapose`](#alphapose)
- [Inference Output](#inference-output)
- [Training](#training)
  - [From raw videos (preprocess + train)](#from-raw-videos-preprocess--train)
  - [From preprocessed data only](#from-preprocessed-data-only)
- [Key Files](#key-files)
- [Troubleshooting](#troubleshooting)
- [Performance Notes](#performance-notes)
- [FAQ](#faq)
- [License](#license)

---

## Overview

The gait module predicts a person’s age from short walking clips by combining four complementary visual submodalities:

1. **GMFlow**: pixelwise motion field, masked to the person region.
2. **Silhouette**: binary person shape per frame.
3. **DensePose**: dense per-pixel body-part labels/UV mapping (we use a mask view).
4. **AlphaPose**: articulated 2D keypoints summarized into tabular features.

Each of the three image-based submodalities is fed into a light **MoViNet-A0** video regressor; AlphaPose features are fed into a **RandomForest** regressor. Their scalar predictions are fused by **XGBoost** to produce a final age estimate. Everything is exposed over simple REST endpoints.

---

## Architecture

```
          ┌───────────────────────────────────────────────────┐
          │                    gait-age (8005)                │
          │  - receives person.zip (video inside)             │
          │  - extracts frames                                │
          │  - calls:                                         │
          │     gmyolo:8009  (frames.zip → flow + silhouettes)│
          │     densepose:8008 (frames.zip → dense masks)     │
          │     alphapose:8010 (video → csv + vis)            │
          │  - runs per-modality regressors + fusion          │
          │  - returns result.zip (CSV + sample images)       │
          └───────────────────────────────────────────────────┘
                 ↑                  ↑                   ↑
                 │                  │                   │
        ┌────────┘        ┌─────────┘         ┌────────┘
        │                 │                    │
   gmyolo (8009)     densepose (8008)     alphapose (8010)
GMFlow+YOLO,zip out  DensePose masks zip  AlphaPose csv+vis zip
```

- All containers are stateless and communicate over HTTP.
- The **top-level `gait-age` service** orchestrates calls, normalizes outputs, runs inference, and zips results.

---

## Repositories & Directories

Typical monorepo layout (illustrative):

```
newGait/
├─ gait-age/                # top-level orchestrator
│  ├─ Dockerfile
│  ├─ app.py                # REST API, orchestration, fusion
│  ├─ gait_age/             # scripts/, models/, utils/
│  │  └─ scripts/inference_boosted.py
│  ├─ training_result/      # pre-trained modality + fusion artifacts
│  └─ vid_to_frames.py
├─ gmyolo/
│  ├─ Dockerfile
│  ├─ app.py                # YOLO masking + GMFlow inference
│  └─ pretrained/           # gmflow_sintel-*.pth
├─ densepose/
│  ├─ Dockerfile
│  ├─ app.py                # detectron2 DensePose “dp_segm”
│  └─ model_final_d366fa.pkl
└─ alphapose/
   ├─ Dockerfile
   ├─ app.py                # AlphaPose inference + JSON→CSV + vis
   └─ model/                # *.yaml & *.pth checkpoints
```

---

## Containers

### 1) `gait-age` (orchestrator & fusion)

- **Base**: `tensorflow/tensorflow:2.15.0-gpu`
- **Ports**: `8005/tcp`
- **Responsibilities**:
  - Accept a **zip** containing a single “person” directory (e.g. `patient_001`) with a **single video file**.
  - Extract frames; bundle frames to ZIP.
  - Call downstream services:
    - `gmyolo` with frames ZIP → masked GMFlow + silhouettes.
    - `densepose` with frames ZIP → dense part-mask images.
    - `alphapose` with original video → keypoint CSV + 5 vis images.
  - Normalize filenames (e.g., `001.png … 020.png`).
  - Run `scripts/inference_boosted.py`: per-modality MoViNet inference + RF on AlphaPose + XGBoost fusion.
  - Package **`result.zip`**: `boosted_predictions.csv`, `modality_predictions.csv` (per-submodality scalars), and preview images.

> Endpoint: **`POST /predict`** (form field name: `folder=@person.zip`)

**Key choices in `Dockerfile`:**
- Pin scientific stack (scikit-learn, xgboost, opencv-python-headless) and TF 2.15 for CUDA compatibility.
- Include `ffmpeg` for frame extraction.
- Mount `training_result/` inside image at `/training_result` for inference.

---

### 2) `gmyolo` (GMFlow + Silhouette)

- **Base**: `nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04`
- **Ports**: `8009/tcp`
- **Responsibilities**:
  - Accept a **frames archive** (zip/tar).
  - Run **GMFlow** to compute flow visualizations per frame.
  - Run **YOLOv8-seg** on the original frame to obtain a person mask.
  - Produce:
    - `cropped/` **masked optical-flow** PNGs.
    - `silhouette/` **binary silhouettes** derived from YOLO masks.

> Endpoint: **`POST /infer`** (form field name: `file=@frames.zip`)

**Notes:**
- GMFlow checkpoint expected at `/workspace/gmflow/gmflow_sintel-*.pth` (provided under `pretrained/`).
- YOLO model: `yolov8n-seg.pt` (auto-downloaded by `ultralytics`).

---

### 3) `densepose` (semantic body parts)

- **Base**: `pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime`
- **Ports**: `8008/tcp`
- **Responsibilities**:
  - Accept a **frames archive** (zip/tar).
  - Convert incoming images to JPEG as needed (robustness).
  - Call Detectron2 DensePose (project’s `apply_net.py`) with target **`dp_segm`**.
  - Output: PNG masks per frame in a ZIP.

> Endpoint: **`POST /infer`** (form field name: `archive=@frames.zip`)

**Notes:**
- Detectron2 installed from Git, DensePose run from `/detectron2/projects/DensePose`.
- Patches applied to produce `.png` outputs and a black background mask variant compatible with the downstream MoViNet.

---

### 4) `alphapose` (2D keypoints + vis)

- **Base**: `nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04` with Python 3.10 venv
- **Ports**: `8010/tcp`
- **Responsibilities**:
  - Accept a **video** or a **zip of frames**.
  - Run AlphaPose with ResNet-based detector + pose model.
  - Convert AlphaPose JSON to a **flat CSV** with columns:
    `frame,index,keypoint,x,y,score,person_id`.
  - Collect **5 evenly spaced vis frames** (black background patch).
  - Return a ZIP containing `alphapose.csv` and `vis/`.

> Endpoint: **`POST /infer`** (form field name: `file=@video.mp4`)

**Notes:**
- Tracking (`--pose_track`) is **disabled** for robustness; CSV includes `person_id` if present (0 otherwise).
- The container builds OpenCV from source for compatibility and pins numpy to avoid ABI churn.

---

## Data Conventions

- **Person folder**: `patient_001`, `person_07`, … (prefix is flexible as long as it starts with `patient` or `person`).
- **Input to `gait-age`**: a **zip** containing exactly one such folder with **a single video** inside (e.g., `patient_001/walk.mp4`).
- **Frames**: internally extracted and renumbered sequentially (`001.png`, `002.png`, …) for modalities that need images.
- **Output**: per-modality images are grouped under `images/{silhouette, optical_flow, semantic_segmentation, alphapose}/{patient}/`.

---

## Build & Run

### Docker images

Build from each directory:

```bash
# alphapose
cd alphapose
docker build -t alphapose:latest .

# densepose
cd ../densepose
docker build -t densepose:latest .

# gmyolo (GMFlow + silhouettes)
cd ../gmyolo
docker build -t gmyolo:latest .

# gait-age (orchestrator + fusion)
cd ../gait-age
docker build -t gait-age:latest .
```

### Create a shared Docker network

```bash
docker network create gait-net
```

### Run the containers

> Ensure NVIDIA runtime is available (`--gpus all`) where applicable.

```bash
# gmyolo (8009)
docker run --rm --gpus all --network gait-net -p 8009:8009 --name gmyolo gmyolo:latest

# densepose (8008)
docker run --rm --gpus all --network gait-net -p 8008:8008 --name densepose densepose:latest

# alphapose (8010)
docker run --rm --gpus all --network gait-net -p 8010:8010 --name alphapose alphapose:latest

# gait-age (8005) – mount pre-trained weights used at inference
docker run --rm --gpus all --network gait-net -p 8005:8005 \
  --name gait-age gait-age:latest
```

- The `gait-age` container expects its internal `/training_result` directory to contain the pre-trained artifacts (baked into the image as shown in the provided Dockerfile). If you want to override with your own, mount a volume:
  ```bash
  -v $PWD/training_result:/training_result
  ```

---

## HTTP APIs & cURL

### Top-level: `gait-age`

**Endpoint:** `POST http://localhost:8005/predict`  
**Field:** `folder=@person.zip` (ZIP that contains `patient_XXX/<video>`)  
**Returns:** `results.zip`

**Example:**

```bash
# Prepare a zip with exactly one folder containing a single video
zip -r patient_001.zip patient_001/

# Call gait-age
curl -X POST http://localhost:8005/predict \
  -F folder=@patient_001.zip \
  --output gait_results.zip
```

### `gmyolo`

**Endpoint:** `POST http://localhost:8009/infer`  
**Field:** `file=@frames.zip` (ZIP with images `.png|.jpg|.jpeg`)  
**Returns:** `cropped_results.zip` with:
- `cropped/` masked GMFlow images  
- `silhouette/` silhouettes

```bash
curl -X POST http://localhost:8009/infer \
  -F file=@frames.zip \
  --output gmflow_out.zip
```

### `densepose`

**Endpoint:** `POST http://localhost:8008/infer`  
**Field:** `archive=@frames.zip` (ZIP/TAR with images)  
**Returns:** `densepose_results.zip` (PNG masks)

```bash
curl -X POST http://localhost:8008/infer \
  -F archive=@frames.zip \
  --output densepose_out.zip
```

### `alphapose`

**Endpoint:** `POST http://localhost:8010/infer`  
**Field:** `file=@video.mp4` **or** `file=@frames.zip`  
**Returns:** `alphapose.zip` with:
- `alphapose.csv` (flat keypoint CSV)
- `vis/` (5 evenly spaced sample images)

```bash
curl -X POST http://localhost:8010/infer \
  -F file=@patient_001.mp4 \
  --output alphapose_out.zip
```

---

## Inference Output

Calling the top-level `gait-age` returns **`results.zip`** with:

```
output/
  boosted_predictions.csv         # final fused prediction per subject
  modality_predictions.csv        # per-submodality scalars used by fusion
images/
  silhouette/{patient}/...png     # sample frames
  optical_flow/{patient}/...png   # masked GMFlow frames
  semantic_segmentation/{patient}/...png # DensePose masks
  alphapose/{patient}/...png      # 5 vis frames returned by AlphaPose
```

### CSV Schemas

- `boosted_predictions.csv`
  ```
  ID,Predicted_Age
  patient_001,39.5
  ```
- `modality_predictions.csv`
  ```
  ID,pred_silhouette,pred_gmflow,pred_densepose,pred_alphapose
  patient_001,37.322,39.969,41.187,40.221
  ```

> These per-modality scalars are the features for the XGBoost fusion model.

---

## Training

Two supported workflows.

### From raw videos (preprocess + train)

`how_to_train.txt` describes a self-contained Docker command:

```bash
docker run --gpus all -it --rm \
  --network host \
  -v "$PWD":/workspace -w /workspace \
  tensorflow/tensorflow:2.20.0-gpu \
  bash -lc 'pip install -U pip && \
            pip install tensorflow-hub scikit-learn xgboost pandas requests opencv-python-headless joblib && \
            python /workspace/new_multimodal_training_script.py \
              --videos_dir /workspace \
              --labels_csv /workspace/labels.csv \
              --save_dir /workspace/results'
```

This script:
- Extracts frames from each `patient_xxx` folder’s video.
- Calls `gmyolo`, `densepose`, `alphapose` to materialize the four submodalities under `results/preprocessed/`.
- Trains MoViNet regressors per image modality, a RandomForest on AlphaPose CSVs, and finally an XGBoost fusion model.
- Saves artifacts under `results/`.

### From preprocessed data only

```bash
docker run --gpus all -it --rm \
  --network host \
  -v "$PWD":/workspace -w /workspace \
  tensorflow/tensorflow:2.20.0-gpu \
  bash -lc 'pip install -U pip && \
            pip install tensorflow-hub scikit-learn xgboost pandas joblib opencv-python-headless==4.10.0.84 && \
            python /workspace/train_from_preprocessed.py \
              --data_root /workspace/results/preprocessed \
              --labels_csv /workspace/labels.csv \
              --save_dir /workspace/results_direct \
              --modalities silhouette,gmflow,densepose \
              --use_alphapose'
```

This script:
- Loads precomputed `silhouette/`, `gmflow/`, `densepose/`, and `alphapose_csv/`.
- Trains the same set of models and writes checkpoints + `fusion_model.joblib`.

> **Pretrained inference**: The `gait-age` container expects pre-trained weights under `/training_result/` (baked into the image or mounted); these include the per-modality MoViNet checkpoints and the `fusion_model.joblib`.

---

## Key Files

- **gait-age**
  - `app.py` — REST API; orchestrates calls to subcontainers; composes ZIP result.
  - `gait_age/scripts/inference_boosted.py` — loads checkpoints; runs per-modality inference & fusion; writes `boosted_predictions.csv` and `modality_predictions.csv`.
  - `vid_to_frames.py` — extracts evenly sampled PNG frames from a video.

- **gmyolo**
  - `app.py` — archive input → GMFlow → YOLO seg → outputs `cropped/` & `silhouette/`.
  - `pretrained/gmflow_sintel-*.pth` — GMFlow weights.

- **densepose**
  - `app.py` — archive input → `apply_net.py show ... dp_segm` → PNG masks.
  - `model_final_d366fa.pkl` — DensePose R50 FPN weights.

- **alphapose**
  - `app.py` — video input → AlphaPose JSON → CSV + 5 vis images.
  - `model/*.yaml`, `model/*.pth` — detector & pose checkpoints.

---

## Troubleshooting

- **AlphaPose returns NaN / mismatched features**  
  Ensure the **RandomForest model** used at inference expects the same feature dimensionality as your `alphapose.csv`. If you trained RF on mean-reduced numeric columns, keep the same preprocessing during inference. If a CSV has too few numeric columns (or formatting differs), the RF will reject the input and your pipeline may log `nan` for that submodality. Validate by printing the shape of the numeric vector extracted from `alphapose.csv`.

- **Tracking IDs missing / multiple persons**  
  Pose tracking (`--pose_track`) is disabled. The CSV uses `person_id=0` by default. If videos contain multiple people, the JSON may include multiple detections per frame; your downstream reducer should either filter by score, spatial prior, or consistently aggregate (e.g., mean over persons) before feeding RF.

- **GMFlow output empty**  
  Check that the `gmflow_sintel-*.pth` checkpoint exists at `/workspace/gmflow/` inside the container and that your frames are named with standard image extensions. Also confirm that YOLO produces a non-empty mask; otherwise, masked flow will be all zeros and may be filtered out.

- **DensePose writes no images**  
  The DensePose container converts inputs to JPEG then runs `apply_net.py` with `dp_segm`. Ensure the `model_final_d366fa.pkl` path matches the Dockerfile and that your images are valid RGB (the container will convert, but log warnings if corrupted).

- **File not a valid ZIP**  
  The top-level service expects a **zip** that contains exactly **one** folder with a single video. If you send a zip of frames directly to `gait-age`, the call will fail; only subcontainers accept frames archives.

- **CUDA / GPU issues**  
  Match container CUDA versions to host drivers. For TensorFlow 2.15 and PyTorch 2.1 or CUDA 12.8 images, ensure host NVIDIA drivers are sufficiently recent. You can force CPU for training scripts with `--cpu` (in `train_gait_minimal.py`) to debug.

- **Output images missing in `results.zip`**  
  The orchestrator samples mid-sequence frames from each modality folder. If those modality folders are empty (e.g., upstream call failed), the images will be absent. Check logs for `[GMFlow]`, `[DensePose]`, or `[AlphaPose]` errors.

---

## Performance Notes

- **MoViNet-A0** backbones were chosen for efficiency on short clips. If latency permits, you can upgrade to larger variants (`a1`, `a2`, …) by re-training and updating checkpoints.
- The dense/flow/silhouette modalities leverage simple, robust preprocessing; most “calibration” cost is model inference, not data wrangling.
- Batching at the top-level is per-subject; if you need throughput, parallelize over patients at the caller level or run multiple container replicas behind a load balancer.

---

## FAQ

**Q: Can I call the subcontainers directly?**  
A: Yes. Each service is independently usable (see cURL examples). The top-level `gait-age` just orchestrates them and runs fusion.

**Q: Do I have to provide AlphaPose?**  
A: AlphaPose is an integral submodality for the fusion model. If omitted during training, do not expect good fusion performance unless you retrain without it.

**Q: What if my video contains multiple people?**  
A: The system is optimized for single-person gait. You can pre-crop/person-track upstream, or post-filter AlphaPose detections by score before reducing to a single tabular vector.

**Q: Can I swap YOLOv8-seg for another instance segmenter?**  
A: Yes, as long as you output binary masks aligned to input frames; the GMFlow masking and silhouette steps are simple NumPy operations.

---

## License

This repository integrates third-party research code and models (GMFlow, DensePose, AlphaPose, YOLO). Please consult their respective licenses before commercial use.

---
