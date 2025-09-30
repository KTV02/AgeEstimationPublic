# 🎥 Feature Extraction Service

This container runs a **FastAPI-based pipeline** for extracting multimodal features from short video clips, including:

- 🧍 Face embeddings
- 👣 Gait Energy Images (GEIs)
- 🗣️ Voice embeddings (via diarization & speaker matching)

It is designed to operate **autonomously in a multi-container setup**, communicating with dedicated model inference services (face, voice, gait) over HTTP.

---

## 🚀 Overview

```text
FastAPI service for *video–feature extraction*  
──────────────────────────────────────────────

✓  Loads YOLO-v8 person/face detector **once** at container start  
✓  Loads pyannote-audio speaker-diarization pipeline **once**  
✓  Exposes a **non-blocking** POST /process endpoint:  
      • accepts either an uploaded video file  
      • or a ?videopath= query pointing to a local file  
      • returns {job_id, status} immediately  
✓  Heavy pipeline runs in background; poll /status/{job_id}  
✓  Keeps all helper logic (walking detection, GEI, speaker matching)  
✓  Sends feature inputs to face/voice/gait inference services (if available)
✓  Continues gracefully if any modality fails (e.g., container offline)
```

---

## 🧠 Features

### 🎯 Intelligent Feature Extraction
- Detects visible people using YOLOv8
- Uses facial landmarks & sharpness to extract best-quality face frames
- Filters duplicate faces via face embeddings
- Identifies walking sequences and computes Gait Energy Images (GEIs)
- Extracts audio and applies speaker diarization via `pyannote.audio`
- Matches speakers to visual tracks using mouth–voice energy correlation

### 🔄 Background Task Execution
- Long-running processing happens **in the background**
- Users can poll job status with the job ID

### 🤖 Interoperable Model Integration
- Sends extracted data to external model APIs via HTTP `POST`:
  - `face-age:8000/predict`
  - `voice-age:8001/predict`
  - `gait-age:8002/predict`
- Each call is wrapped in a `try/except` block to allow partial success
- Results are printed and saved to a JSON summary

---

## 📦 Setup

1. Clone the repo and enter the `features/` directory:
   ```bash
   cd features/
   ```

2. Create a `.env` file with your Hugging Face token:
   ```bash
   echo "HF_TOKEN=hf_your_secret_token" > .env
   ```

3. Build and run via Docker Compose (see root `docker-compose.yml`) or individually:
   ```bash
   docker build -t feature-extraction .
   docker run --rm -p 8003:8003 --gpus all --env HF_TOKEN=... feature-extraction
   ```

---

## 🔌 API Endpoints

### `POST /process`
Start a background job:

- Provide either:
  - A video upload (`file=...`)
  - Or a `?videopath=...` query (local path inside the container)

Example: 
```
  curl -X POST http://localhost:8003/process \
  -F "file=@/path/to/your/video.mp4"
```

Returns:
```json
{
  "job_id": "abc123",
  "status": "queued"
}
```

### `GET /status/{job_id}`
Poll this to check the status of a job:
- `"running"`
- `"done"`
- or `"error: <msg>"`

### `DELETE /cleanup/{job_id}`
Delete all temporary files associated with a job, including:
- Video upload
- Audio WAV
- JSON output
- Image/audio result folder

Returns:
```json
{
  "job_id": "abc123",
  "deleted": true
}
```

---

## 📁 Outputs

Each job creates a directory tree under `data/temp/matches/` with:
- `image.png`: face crop (if available)
- `gei.png`: GEI (if walking detected)
- `*.wav`: voice segment (if detected & matched)

A JSON summary file is saved as:
```text
data/temp/features_<job_id>.json
```

---

## 📚 Requirements

All dependencies are listed in `requirements.txt`. Major components:

- `face-recognition`, `dlib`
- `ultralytics` (YOLOv8)
- `pyannote.audio`
- `moviepy`, `pydub`, `opencv-python-headless`
- `requests`, `fastapi`, `uvicorn`
- `torch`, `torchaudio`

---

## 🔒 Notes

- This container expects the voice, face, and gait model containers to be reachable by hostname (e.g., `http://voice-age:8001`)
- If a model container is unreachable, the pipeline will skip that modality gracefully
- Set `HF_TOKEN` via `.env` or environment variable to enable `pyannote.audio` diarization

---
