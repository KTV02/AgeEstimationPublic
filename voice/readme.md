# Voice-Based Age and Gender Prediction using Wav2Vec2 (ONNX)

This project demonstrates a fully functional pipeline for predicting a speaker’s ** age** and **gender** using only their voice. It uses a pre-trained [Wav2Vec2 model](https://arxiv.org/abs/2306.16962), exported to ONNX, and is designed to run seamlessly in this Google Colab: https://drive.google.com/file/d/1n5RZczgRvc_HracgQZY5M--wA49EmrOy/view?usp=sharing
The setup instructions and more information about running the model inside a docker container can be found below

## What This Project Does

- Predicts the **age** (0–100 years) of a speaker from a WAV file
- Classifies **gender** as one of: `child`, `female`, `male`
- Uses a **sliding window approach** for more stable gender predictions (Calculates age etc. in multiple sections of the audio)
- Supports two model variants:
  - 6-layer Wav2Vec2 ONNX model (fast)
  - 24-layer Wav2Vec2 ONNX model (more accurate)
- Visual preview and audio playback included
- Minimal dependencies, runs in Google Colab or Jupyter

##  Model Details

- Based on: “Speech-based Age and Gender Prediction with Transformers” (Burkhardt et al., 2023)
- Architecture: Wav2Vec2-Large-Robust, fine-tuned
- Exported to ONNX by audEERING and published on Zenodo
- Models:
  - 6-layer: `w2v2-L-robust-6-age-gender.25c844af-1.1.1.zip`
  - 24-layer: `w2v2-L-robust-24-age-gender.728d5a4c-1.1.1.zip`
- Input: 16 kHz mono WAV audio, min. ~2 seconds recommended
- Output:
  - `logits_age`: scalar ∈ [0, 1], scaled to 0–100 years
  - `logits_gender`: 3-class logits → softmax over `[child, female, male]`




## Voice Modality: Docker Container

This container wraps the **wav2vec2 ONNX model** for age and gender prediction from raw voice input. It exposes a lightweight **FastAPI** server that supports GPU inference via **ONNX Runtime with CUDA**.  

It is designed to be used in a modular multimodal age prediction pipeline alongside gait and face/body models.

---

### File Structure

```bash
voice/
├── app.py               # FastAPI app with ONNX model logic
├── Dockerfile           # GPU-enabled ONNX Runtime image
├── requirements.txt     # Python dependencies
└── README.md            # Documentation
```

---

### SETUP LINUX DOCKER

###Install Docker Desktop for your OS  
https://docs.docker.com/engine/install/

---

### Installation: NVIDIA Container Toolkit

#### For Linux (Ubuntu/Debian)  
FOR OTHER DISTROS CHECK OUT THIS GUIDE: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

```bash
# Step 1: Add NVIDIA package repositories
sudo apt-get update
sudo apt-get install -y curl gnupg
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Step 2: Install the toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Step 3: Configure Docker to use NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker

# Step 4: Restart Docker
sudo systemctl restart docker
```

---

###  Checklist

```bash
# 1. Check if your host GPU is visible
nvidia-smi

# 2. Test GPU access from Docker
docker run --rm --gpus all nvidia/cuda:12.2.0-base nvidia-smi
```

---



### How to Build and Run

```bash
# Step into the voice module
cd voice

# Build the Docker image
docker build -t voice-age .

# Run the container with GPU access
docker run --rm --gpus all -p 8001:8001 voice-age
```

The container will expose the service at `http://localhost:8001/predict`.

---

### API Endpoint

```http
POST /predict
```

**Description**: Upload a `.wav`, `.mp3`, or `.ogg` file.  
**Returns**: Estimated biological age (0–100) and gender distribution.

#### Example Request:
```bash
curl -X POST -F "file=@voice_sample.wav" http://localhost:8001/predict
```

#### Example Response:
```json
{
  "age": 29.6,
  "gender": {
    "child": 0.02,
    "female": 0.91,
    "male": 0.07
  }
}
```

---

### Model Details

- **Architecture**: Wav2Vec2-large-robust (6-layer)
- **Format**: ONNX (loaded via `audonnx`)
- **Source**: [Zenodo export](https://zenodo.org/record/7761387)
- **Inputs**: Raw waveform (resampled to 16kHz, mono)
- **Outputs**:
  - `logits_age`: scaled float ∈ [0, 1] → converted to age ∈ [0, 100]
  - `logits_gender`: 3-class logits → softmaxed to gender distribution

---

### Inference Pipeline

- Gender is computed using a **sliding window**:
  - `window size = 2s`, `step = 1s`
  - Gender scores are averaged across windows
- Age is computed on the **full signal**

---

### Runtime Environment

```text
Base image:  onnxruntime/onnxruntime:cuda
CUDA:        Provided by base
Audio libs:  librosa, soundfile, numpy
Web API:     FastAPI, Uvicorn
Model tools: audonnx, audeer
```

### SETUP JUPYTERLAB 
## Folder/Notebook Structure

- `age_gender_prediction.ipynb`: Main Colab-compatible notebook
- `README.md`: Project documentation
- `/model`: Cached ONNX model files from Zenodo
- `/cache`: Temporary download folder

## Key Features in the Script

- Audio upload via Google Colab UI
- Signal validation and zero-padding (to ensure 3s input)
- Inference over overlapping 2-second windows (with 1s step)
- Mean-softmax over logits for robust gender output
- Model switching between 6-layer and 24-layer versions
- Visualization: waveform preview, optional logit plotting
- Confirmed label mapping from ONNX model metadata (`['child', 'female', 'male']`)

## Known Limitations

- The model may be biased toward training data (accent, tone, age group)
- Very short or silent audio clips lead to unreliable predictions
- Gender classification is categorical — it doesn't account for non-binary identities
- Requires a clean voice signal (no overlapping speech)




## Citation

This work uses models from:

Burkhardt, F., Wagner, J., Wierstorf, H., Eyben, F., & Schuller, B. (2023).  
**Speech-based Age and Gender Prediction with Transformers.**  
_15th ITG Conference on Speech Communication_  
[arXiv:2306.16962](https://arxiv.org/abs/2306.16962)

Also see [audEERING GitHub](https://github.com/audeering) and [Zenodo model export](https://zenodo.org/record/7761387).

## External Resources

- [Common Voice Dataset (Mozilla)](https://commonvoice.mozilla.org/en/datasets)
- [Zenodo ONNX Model Release](https://zenodo.org/record/7761387)
- [Hugging Face: wav2vec2-large-robust](https://huggingface.co/audeering)

---
