"""
FastAPI service for age- and gender-prediction from raw voice.
Upload WAV/MP3/OGG and receive JSON like:
{
  "age": 29.8,
  "gender": {"child": 0.01, "female": 0.85, "male": 0.14}
}
"""
import io
import os
import zipfile
import numpy as np
import soundfile as sf
import librosa
import audeer
import audonnx
from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import Tuple

# ------------------------------------------------------------------
# 1. Download & load ONNX model at startup
# ------------------------------------------------------------------
MODEL_URL  = ("https://zenodo.org/record/7761387/"
              "files/w2v2-L-robust-24-age-gender.728d5a4c-1.1.1.zip")
CACHE_ROOT = "cache"
MODEL_ROOT = "model"          # extraction target
SAMPLING_RATE = 16_000        # model input rate

def _ensure_model() -> audonnx.Model:
    os.makedirs(CACHE_ROOT, exist_ok=True)
    os.makedirs(MODEL_ROOT,  exist_ok=True)

    onnx_path = os.path.join(MODEL_ROOT, "model.onnx")
    if not os.path.isfile(onnx_path):
        archive = audeer.download_url(MODEL_URL, CACHE_ROOT, verbose=True)
        zipfile.ZipFile(archive).extractall(MODEL_ROOT)
    return audonnx.load(MODEL_ROOT)

model  = _ensure_model()
LABELS = model.labels("logits_gender")  # ['child', 'female', 'male']

# ------------------------------------------------------------------
# 2. Helper: robust audio loader + inference
# ------------------------------------------------------------------
def _load_waveform(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Return mono float32 waveform, resampled to model SR if needed."""
    try:
        signal, sr = sf.read(io.BytesIO(audio_bytes), always_2d=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read audio: {e}")

    if signal.size == 0:
        raise HTTPException(status_code=400, detail="Empty audio file")

    # stereo → mono
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    # resample if needed
    if sr != SAMPLING_RATE:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=SAMPLING_RATE)

    return signal.astype(np.float32), SAMPLING_RATE


def predict_age_gender(signal: np.ndarray, sr: int):
    preds = model(signal, sr)

    # gender probs
    logits_g = preds["logits_gender"].flatten()
    probs_g  = np.exp(logits_g) / np.sum(np.exp(logits_g))

    # age
    age_years = preds["logits_age"].item() * 100
    return age_years, probs_g

# ------------------------------------------------------------------
# 3. FastAPI app
# ------------------------------------------------------------------
app = FastAPI(title="Voice Age/Gender API", version="1.1")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    signal, sr  = _load_waveform(audio_bytes)

    age, gender_probs = predict_age_gender(signal, sr)

    return {
        "age": round(age, 1),
        "gender": {lab: float(p) for lab, p in zip(LABELS, gender_probs)}
    }