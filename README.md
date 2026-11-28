#  Multimodal Age Prediction Pipeline

This repository hosts a **fully Dockerized, modular AI system** for estimating a person’s age from **video** using three complementary modalities:

- 👤 **Face & body appearance** (MiVOLO-based transformer)
- 👣 **Gait pattern** (4 submodalities: GMFlow optical flow, silhouettes, DensePose, AlphaPose keypoints)
- 🎙️ **Voice/audio** (Wav2Vec2-based ONNX model)

All services run as **separate Docker containers** with clear REST APIs and optional GPU acceleration.  
The pipeline automatically preprocesses raw video into the necessary modality-specific inputs and fuses predictions using a boosted ensemble.

---

##  Project Structure

```text
.
├── docker-compose.yml           ← Master Compose file for orchestration
├── frontend/                    ← Web-based user interface (nginx + Vue)
├── features/                    ← FastAPI-based feature extraction & orchestration
├── face/                        ← Face & body age prediction (MiVOLO)
├── voice/                       ← Voice-based age prediction (Wav2Vec2 ONNX)
└── newGait/
    ├── gait/                    ← Gait orchestration & boosted fusion
    ├── gmyolo/                  ← GMFlow optical flow + YOLOv8 silhouettes
    ├── densepose/               ← DensePose body-part segmentation (Detectron2)
    └── alphapose/               ← AlphaPose 2D keypoints + random forest
```

Each directory contains a **self-contained Docker module** exposing a FastAPI service.

---

##  Pipeline Flow

```text
  [Input Video]
        │
        ▼
  Feature Extraction Container (features/)
        ├── Audio → voice-age
        ├── Faces → face-age
        └── Gait → gait-age
                       ├─ GMFlow + Silhouettes (gmyolo)
                       ├─ DensePose
                       └─ AlphaPose
        ▼
    Ensemble (XGBoost)
        ▼
     Final Age Estimate
```

- **Feature Extraction**: extracts audio, faces, and gait frames; calls modality-specific containers.
- **Voice-age**: predicts age & gender using Wav2Vec2-Large-Robust.
- **Face-age**: predicts age from faces and bodies using MiVOLO.
- **Gait-age**: orchestrates 4 gait submodalities (GMFlow, silhouettes, DensePose, AlphaPose) and fuses their predictions with a boosted regressor.
- **XGB ensemble**: combines all available modalities for final age.

All communication happens via HTTP between containers inside the internal Docker network (`age-net`).

---

##  Docker Compose Architecture

Key services and exposed ports:

| Service              | Port  | Role                                                                 |
|----------------------|-------|---------------------------------------------------------------------|
| `frontend`           | 8080  | Static web UI served by nginx                                       |
| `feature-extraction` | 8003  | Preprocessing & coordination                                       |
| `face-age`           | 8000  | MiVOLO face/body age model                                          |
| `voice-age`          | 8001  | Wav2Vec2 ONNX voice age model                                       |
| `gait-age`           | 8005  | Gait inference orchestrator + fusion                               |
| `gmyolo`             | 8009  | GMFlow optical flow + YOLOv8 silhouettes                           |
| `densepose`          | 8008  | DensePose body-part segmentation                                   |
| `alphapose`          | 8010  | AlphaPose 2D keypoints + random forest predictions                  |
| `xgb`                | 8007  | Final multimodal XGBoost ensemble                                  |

All GPU-enabled services inherit a common configuration block in `docker-compose.yml` that exposes available CUDA devices.

---

##  Running the System

### 1. Clone and set up environment

```bash
git clone https://github.com/yourname/multimodal-age-pipeline.git
cd multimodal-age-pipeline
```

If you need Hugging Face token for diarization (voice):

```bash
echo "HF_TOKEN=hf_your_token_here" > .env
```

### 2. Download missing model files (hosted externally)
```bash
python fetch_assets.py
```

### 3. Build and start everything

```bash
docker compose up --build
```

This launches all containers and connects them over the `age-net` Docker network.  
The front-end will be available at [http://localhost:8080](http://localhost:8080).

---

## 📡 API Usage

### ➤ Feature Extraction (Main entrypoint)

```bash
curl -X POST http://localhost:8003/process \
  -F "file=@/path/to/video.mp4"
```

This endpoint:
- Extracts audio, face images, and gait frames.
- Calls voice-age, face-age, and gait-age services automatically.
- Returns a JSON with all predictions and stores intermediate files in `/features/data/temp`.

---

### ➤ Direct Modality APIs

#### Face Age
```bash
curl -X POST http://localhost:8000/predict \
  -F "image=@face.jpg"
```

#### Voice Age
```bash
curl -X POST http://localhost:8001/predict \
  -F "audio=@sample.wav"
```

#### Gait Age
```bash
curl -X POST http://localhost:8005/predict \
  -F "folder=@patient_videos.zip"
```
- `gait-age` expects a ZIP with per-person folders containing raw videos.
- Internally calls GMFlow/silhouettes, DensePose, and AlphaPose.

##### Gait Subservices (optional direct testing)

GMFlow + Silhouette:
```bash
curl -X POST http://localhost:8009/infer \
  -F "file=@frames.zip"
```

DensePose:
```bash
curl -X POST http://localhost:8008/infer \
  -F "archive=@frames.zip"
```

AlphaPose:
```bash
curl -X POST http://localhost:8010/infer \
  -F "file=@clip.mp4"
```

---

##  Outputs

- Each job produces a result ZIP with:
  - **`boosted_predictions.csv`** — fused age predictions
  - **`per_modality_predictions.csv`** — individual modality outputs
  - Intermediate visualizations (mid-sequence frames, AlphaPose keypoints, silhouettes, DensePose)
- Default output folder: `features/data/temp/`

---

##  Requirements

- **Docker** & **Docker Compose**
- **GPU with CUDA** (recommended for speed)
- No local Python environment needed; everything is inside containers.

---

##  Explainability

- **Face**: LIME-based heatmaps can be generated to visualize important image regions.
- **Voice**: Sliding window inference gives per-segment predictions for interpretability.
- **Gait**: Intermediate submodalities (optical flow, silhouettes, DensePose, AlphaPose) can be inspected individually to understand how the gait age was derived.

---

##  Future Work

- Improve gait training with larger, uncensored RGB datasets.
- Refine ensemble learning once better multimodal data exists.
- Extend explainability methods across all modalities.

---

##  License

The project's own code is released under the [MIT License](LICENSE). The bundled third-party components, such as MiVOLO, Health&Gait (GPL-3.0), AlphaPose, DensePose, GMFlow, the Ultralytics YOLO weights and the Wav2Vec2 model, keep their own licenses.
