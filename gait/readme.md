# This is the old approach to gait estimation. (deprecated and not used in final docker-compose.yml)

#  Gait-Based Age Prediction using EfficientNet

This project estimates a person's **biological age** based on their **Gait Energy Image (GEI)** using deep learning. The approach leverages **EfficientNet-B1**, pretrained on ImageNet, fine-tuned on the **OU-ISIR Gait Database (OULP-Age)**.
The dataset zip can be found [here](https://1drv.ms/u/c/20e5dfcb62ab71b2/EZ4t7DrM92NPjql6lMw_kMcBmZEQaqyR0dr3UvwobkxSow?e=D68sq9)

---

##  Project Overview

- **Input**: Pre-computed GEIs (`.png`), one per subject.
- **Output**: Predicted age (regression in years).
- **Architecture**: EfficientNet-B1 with a modified output layer.
- **Loss Function**: Mean Squared Error (MSE)
- **Optimization**: Adam with mixed precision training (AMP)
- **Target Use**: Biological age estimation from gait in research/clinical settings.

---


## Training Workflow (Summary)

- Data is split according to the two text files (GEI_IDList_...txt)
- Input images resized to 224×224, normalized to [-1, 1]
- Each image is matched to a subject ID and an age label from CSV
- Training loop includes:
  - GPU acceleration
  - Real-time progress via `tqdm`
  - Mixed precision for faster computation
- Final model is saved after training

 The model’s output is a **continuous age estimate** in years. The loss metric (MSE) is expressed in years².

---



##  Gait Modality: Docker Container SETUP

This container wraps an **EfficientNet-B1** model for predicting biological age from **Gait Energy Images (GEIs)**.  
It exposes a GPU-accelerated REST API using **FastAPI**, built on **PyTorch**.

This module is intended to be used as part of a larger multimodal age prediction system (voice, gait, face/body).

---

###  File Structure

```bash
gait/
├── app.py               # FastAPI app and preprocessing
├── Dockerfile           # CUDA-enabled PyTorch runtime
├── requirements.txt     # Python dependencies
├── model.pth            # Trained EfficientNet-B1 checkpoint
└── README.md            # Documentation
```

---
### SETUP LINUX

### Install Docker Desktop for your OS
https://docs.docker.com/engine/install/


###  Installation: NVIDIA Container Toolkit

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

---




```
###  Checklist

```bash
# 1. Check if your host GPU is visible
nvidia-smi

# You should see your GPU model and driver. If not, install NVIDIA drivers.

# 2. Test GPU access from Docker
docker run --rm --gpus all nvidia/cuda:12.2.0-base nvidia-smi

# You should see the same GPU list inside the container.
---
```

###  How to Build and Run (ON LINUX)

```bash
# Step into the gait module
cd gait

# Build the Docker image
docker build -t gait-age .

# Run the container with GPU access (nvidia-container-toolkit must be installed)
docker run --rm --gpus all -p 8002:8002 gait-age
```



The container will expose the service at `http://localhost:8002/predict`.

---

###  API Endpoint

```http
POST /predict
```

**Description**: Upload a `.png` or `.jpg` Gait Energy Image (GEI) and receive an estimated age.

#### Example Request:
You can use demo.png, it should be present in the /gait folder
```bash
curl -X POST -F "file=@demo.png" http://localhost:8002/predict
```

#### Example Response:
```json
{
  "age": 28.4
}
```

---


###  Model Details

- **Architecture**: EfficientNet-B1
- **Task**: Age regression
- **Weights**: Trained on GEIs (assumed normalized)
- **Format**: PyTorch (`model.pth`)
- **Input**:
  - Grayscale GEI image (`.png`, `.jpg`)
  - Resized to 240×240
  - Normalized to mean=0.5, std=0.5
- **Output**: Single float → biological age in years

---

###  Inference Pipeline

- Image is converted to grayscale (`L`)
- Resized to 240×240 pixels
- Normalized and passed to the model
- Model returns a single float (`age ∈ ℝ⁺`)

---

###  Runtime Environment

```text
Base image:  nvcr.io/nvidia/pytorch:22.10-py3
Framework:   FastAPI, PyTorch, EfficientNet
Image libs:  Pillow, torchvision
Input type:  GEI (preprocessed gait image)
```

---


##  Explainability Integration: LIME & SHAP

To improve the transparency of our age prediction model based on Gait Energy Images (GEIs), we integrated two widely-used explainability frameworks: **LIME** and **SHAP**. These tools help visualize which regions of the input image contribute most to the predicted age, providing insight into how the EfficientNet-B1 model makes decisions.

###  Why Explainability?
Deep neural networks are often criticized as "black boxes." With explainability methods:
- We can identify **which gait features (e.g. leg swing, stride)** are used by the model to infer age.
- We can detect **spurious correlations** or overfitting to irrelevant patterns.
- We enable **interpretability for clinical or scientific review** of gait-based biometrics.

---

###  LIME: Local Interpretable Model-Agnostic Explanations

**LIME** perturbs the input image and learns a local interpretable model around each prediction.

- We use `lime_image.LimeImageExplainer()` to generate local visual explanations.
- Perturbed image patches are evaluated to determine which regions most influence the prediction.
- The output shows **highlighted superpixels**, with green/red overlays indicating positive/negative influence.

**Example usage:**
```python
from lime import lime_image
explainer = lime_image.LimeImageExplainer()
explanation = explainer.explain_instance(input_image, model_predict, ...)
```

---

###  SHAP: SHapley Additive exPlanations

**SHAP** leverages game theory to assign **per-pixel contribution values**.

- We use `shap.GradientExplainer` for models with differentiable layers like EfficientNet.
- SHAP returns a visual heatmap with **red areas increasing** and **blue areas decreasing** the predicted age.
- Values are computed across channels and mapped back to the image space.

**Example usage:**
```python
explainer = shap.GradientExplainer(model, background_images)
shap_values = explainer.shap_values(test_image)
shap.image_plot(shap_values, test_image_numpy)
```

---





##  Setup Guide JUPYTERLAB

### 1. Mount Google Drive (for Colab)
[Click here for the Google Colab Jupyter Notebook](https://colab.research.google.com/drive/1BMcSij33F5o9Hh6jgKegI0K7PoppuOX0?usp=sharing)

Please create a local copy if you change anything!

Store your dataset under:
```
/MyDrive/GaitAgeEstimation/
├── GEI/                       # Folder with GEI PNGs (e.g. 00000123.png)
├── Age_gender_info.csv        # Maps subject ID to age
├── GEI_IDList_train.txt   #all images that belong to training dataset
├── GEI_IDList_test.txt    #all images that belong to test dataset
```
or change the path in the colab script.

### 2. Install dependencies
```bash
pip install torch torchvision pandas matplotlib tqdm
```

### 3. Run training script
The script:
- Loads GEI images and age labels
- Applies preprocessing and normalization
- Trains EfficientNet-B1 using AMP (for speed)
- Plots training vs validation loss
- Saves the model as `efficientnet_age_regressor.pth`

---



##  Evaluation

Once trained, you can use the provided `.pth` model to run inference on unseen GEIs. A utility function is available to:
- Load the model weights
- Preprocess an input GEI
- Return the predicted age as a float

---

##  Example Prediction

```python
predicted_age = predict_age_from_image("GEI/00012345.png", "efficientnet_age_regressor.pth")
print(f"Predicted age: {predicted_age:.2f} years")
```




