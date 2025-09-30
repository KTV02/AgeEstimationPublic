"""
FastAPI app for gait-based age prediction from GEI images (e.g., PNG/JPG).
"""

import io, torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import models, transforms as T
import torch.nn as nn

# ------------------------------------------------------------------
# Define the same class as in training notebook
class AgeRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
        # replace final classifier with single-unit regressor
        in_features = self.base.classifier[1].in_features
        self.base.classifier[1] = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.base(x)

# ------------------------------------------------------------------
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AgeRegressionModel()
    # NOTE: point to the real checkpoint filename
    state_dict = torch.load("model.pth", map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, device

model, device = load_model()

# ------------------------------------------------------------------
# preprocessing must match training (RGB 224×224, mean/std 0.5)
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

app = FastAPI(title="Gait Age API", version="1.0")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    with torch.no_grad():
        age = float(model(tensor).item())

    return {"age": round(age, 1)}