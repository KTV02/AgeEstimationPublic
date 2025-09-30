"""
MiVOLO FastAPI service
----------------------
This interface laods the MiVOLO Model for Age Estimation from Images and
waits for an api call to /predict with a test image to start inference
"""

import argparse
import logging
import os
import csv
import io
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Union, Tuple

import numpy as np
import cv2
import torch
from PIL import Image

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pydantic import BaseModel

from timm.utils import setup_default_logging

from mivolo.data.data_reader import InputType, get_all_files, get_input_type
from mivolo.predictor import Predictor


_logger = logging.getLogger("inference")


#This dataclass is used to pass parameters to the predictor
@dataclass
class SessionConfig:
    detector_weights: str
    checkpoint: str
    with_persons: bool = True
    disable_faces: bool = False
    draw: bool = True
    device: str = "cuda:0"

    # fields that change per-call, so we exclude them from `__init__`
    # and fill them later
    input:   str = field(init=False, repr=False)
    output:  str = field(init=False, repr=False)

    @staticmethod
    def from_args(args) -> "SessionConfig":
        return SessionConfig(
            detector_weights=args.detector_weights,
            checkpoint=args.checkpoint,
            with_persons=args.with_persons,
            disable_faces=args.disable_faces,
            draw=args.draw,
            device=args.device
        )

#This is your actual session config used by the predictor, can be adjusted
cfg = SessionConfig(
    detector_weights="models/yolov8x_person_face.pt",  # path to your YOLOv8 weights
    checkpoint="models/mivolo_imbd.pth.tar",  # path to your MiVOLO model
    with_persons=True,
    disable_faces=False,
    draw=True,
    device="cuda:0")

#Load Model
def _load_model():

    setup_default_logging()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    return Predictor(cfg, verbose=True)

model = _load_model()


#run inference, no image output at the moment
def run_inference(img: Image.Image) -> dict:

    img_rgb = np.array(img.convert("RGB"))
    print("Max RGB start:", img_rgb.max(axis=(0, 1)))
    print("Mean RGB start:", img_rgb.mean(axis=(0, 1)))
    cfg.output = str("MiVOLO/output")
    try:
        detected_objects, output_image, heatMap = model.recognize(img_rgb)
        results = model.results or []
    except Exception as e:
        _logger.exception("Inference failed")  # logs the stack trace
        raise HTTPException(status_code=500, detail="Inference failed. Check server logs.")
    result = results[0]
    if cfg.draw:
        #base = Path(img_path).stem
        print("draw")
        #ATTENTION: name for output is hardcoded ATM
        out_img  = Path(cfg.output) / f"out_test.jpg"
        out_heat = Path(cfg.output) / f"out_test_heatMap.jpg"
        output_path = str(out_img)
        #parent_dir = os.path.dirname(output_path)
        #print(f"Writable? {os.access(parent_dir, os.W_OK)}")
        print("Max RGB", output_image.max(axis=(0, 1)))
        print("Mean RGB:", output_image.mean(axis=(0, 1)))
        ok = cv2.imwrite(output_path, output_image)
        if not ok:
            _logger.error("cv2.imwrite failed for %s", out_img)
        if not np.all(heatMap == 0) and heatMap is not None:
            from PIL import Image
            print("heatmap exists")
            Image.fromarray(heatMap).save(out_heat)
        _logger.info("Saved results to %s", out_img)

    #place mivolo results into json
    return {
        "age": {
            "raw": result["age"],
            "rounded": round(result["age"]),
        },
        "gender": {
            "gender": result["gender"],
            "confidence": result["gender_score"],
        },
    }


#FastAPI calling inference via HTTP and expecting a json as return
app = FastAPI(
    title   = "MiVOLO Age / Gender API",
    version = "0.1.0",
    description = "Demo template – plug MiVOLO inference code into TODO blocks.",
)

class PredictResponse(BaseModel):
    age: dict
    gender: dict


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(None, description="Image file (.jpg/.png)"),
    url : str        = Query(
        None, description="Alternatively, provide an image URL instead of a file"
    ),
):
    if not file and not url:
        raise HTTPException(status_code=400, detail="Provide either file or url")

    # --- Load image ---
    try:
        if file:
            img = Image.open(io.BytesIO(await file.read()))
        else:
            with urllib.request.urlopen(url) as r:
                img = Image.open(io.BytesIO(r.read()))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open image: {e}")

    # --- Run model ---
    try:
        result = run_inference(img)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return result