from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import numpy as np
import xgboost as xgb
import joblib
import os


app = FastAPI()

# Load trained XGBoost meta-model at startup
MODEL_PATH = "agePrediction_xgBoost.joblib"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Meta-model not found at {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

LABELS = ["male", "female"]

# Request/response schemas
class EnsembleRequest(BaseModel):
    ages: List[Optional[float]] = Field(..., description="List of age predictions (voice, face, gait); can contain nulls")
    genders: Optional[List[Optional[Dict[str, float]]]] = Field(None, description="List of gender predictions; may contain nulls")

class EnsembleResponse(BaseModel):
    final_age: float
    combined_gender: Optional[Dict[str, float]]
    individual_ages: List[Optional[float]]


#Hier muss Interface angepasst werden
@app.post("/ensemble-predict", response_model=EnsembleResponse)
async def ensemble_predict(data: EnsembleRequest):
    # Filter out None values in ages
    valid_ages = [age for age in data.ages if age is not None]

    if len(valid_ages) == 0:
        raise HTTPException(status_code=400, detail="At least one valid age must be provided.")

    # If XGBoost expects exactly 3 inputs, fill missing values with mean or default
    while len(valid_ages) < 3:
        valid_ages.append(np.mean(valid_ages))

    X = np.array(valid_ages[:3]).reshape(1, -1)
    final_age = float(model.predict(X)[0])

    result = {
        "final_age": round(final_age, 1),
        "individual_ages": data.ages,
        "combined_gender": None
    }

    # Handle gender aggregation if available
    if data.genders:
        valid_gender_dicts = [g for g in data.genders if g and all(label in g for label in LABELS)]

        if valid_gender_dicts:
            avg_gender = {
                label: float(np.mean([g[label] for g in valid_gender_dicts]))
                for label in LABELS
            }
            result["combined_gender"] = avg_gender

    return result