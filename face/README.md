───────────────────────────────────────────────────────────────────────────────
# MiVOLO Face + Body Age Estimation

This module performs **age estimation based on face and body images**, using the MiVOLO transformer architecture.

- Designed as part of a larger age estimation pipeline (including gait and voice)
- Accepts a single image (with one person) via HTTP
- Returns results in JSON format (no image output currently)

───────────────────────────────────────────────────────────────────────────────
## 🔧 Setup Instructions

### 🔗 Model Checkpoints (place inside `face/models/`)

- **YOLO Detector Weights**  
  https://drive.google.com/file/d/1CGNCkZQNj5WkP3rLpENWAOgrBQkUWRdw/view

- **MiVOLO Checkpoints**  
  https://drive.google.com/file/d/11i8pKctxz3wVkDBlWKvhYIh7kpVFXSZ4/view  
  ➤ After downloading, rename the file to:

  mivolo_imbd.pth.tar

_(Required: The name is hardcoded in the session config)_

───────────────────────────────────────────────────────────────────────────────
## 🐳 Build and Run the Docker Container

### Build:
$ cd face
$ docker build -t face-age -f Dockerfile .

### Run:
$ docker run --rm --gpus all -p 8000:8000 face-age

> This maps port 8000 of the container to your host.  
> The prediction API will be available at: http://localhost:8000/predict

───────────────────────────────────────────────────────────────────────────────
## 📦 Example Inference Call

$ curl -X POST -F "file=@test.jpg" http://localhost:8000/predict | jq

- Remove `| jq` if not installed or desired — it simply formats the JSON output.

───────────────────────────────────────────────────────────────────────────────
## 🩹 Quick Patch Mode

Building the full image can be slow.

If you only want to apply a quick fix (e.g., change `app.py` or model logic), use the minimal `Dockerfile.patch` instead of rebuilding everything.

───────────────────────────────────────────────────────────────────────────────
## 🧠 Model Details

| Item              | Value                                      |
|-------------------|--------------------------------------------|
| Architecture      | MiVOLO (VoLO-based transformer)            |
| Inputs            | RGB crops of face + body (224 × 224)       |
| Outputs           | • Age (regression)                         |
|                   | • Gender (3-class logits)                  |
| Detector          | YOLOv8 for face & body detection           |
| Checkpoint        | models/mivolo_imbd.pth.tar                 |

───────────────────────────────────────────────────────────────────────────────
## ⚙️ Runtime Environment

Base image  : nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04  
Python      : 3.10  
CUDA        : 11.8 (compatible with driver ≥ 515)  
Frameworks  : Torch 2.2.2, TorchVision 0.17.2, Ultralytics YOLOv8  
API Server  : FastAPI + Pydantic (port 8000)

───────────────────────────────────────────────────────────────────────────────
## 📁 Code Structure

- `app.py`  
  FastAPI interface; loads model and handles `/predict` endpoint. Session config (e.g., checkpoint paths) is defined here.

- `multiInferenceNew.py`  
  Optional controller for manual or non-Docker inference (not used in container mode).

- `predictor.py`  
  Main prediction handler. Uses YOLO to extract face/body regions before inference.

- `mi_volo.py`  
  Core MiVOLO model wrapper and LIME explanation logic.

───────────────────────────────────────────────────────────────────────────────
## 🙏 Acknowledgements

Based on:  
**MiVOLO: Multi-input Transformer for Age and Gender Estimation**  
https://github.com/WildChlamydia/MiVOLO/tree/main
───────────────────────────────────────────────────────────────────────────────
