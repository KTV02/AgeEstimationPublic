#!/usr/bin/env python3
"""
Multimodal Age Estimation Training Script

Steps:
1. Preprocess raw patient videos:
   - Extract frames
   - Send to gmyolo (optical flow + silhouettes)
   - Send to densepose
   - Send to alphapose
   - Collect outputs into structured dirs
2. Train:
   - MoViNet regressors on each modality
   - RandomForest on AlphaPose CSVs
   - Fusion with XGBoost

Usage:
  python train_multimodal.py \
    --videos_dir /data/videos \
    --labels_csv /data/labels.csv \
    --save_dir results
"""

import os, glob, zipfile, shutil, time, subprocess, argparse, requests, tempfile
import numpy as np, pandas as pd

from train_gait_minimal import (
    set_seed, train_movinet_on_modality, load_alphapose_rf
)
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib


GMFLOW_URL   = "http://localhost:8009/infer"
DENSEPOSE_URL = "http://localhost:8008/infer"
ALPHAPOSE_URL = "http://localhost:8010/infer"


# ----------------------------- Preprocessing -----------------------------

def safe_request(url, files, out_path, retries=3, wait=5):
    """POST to container, retry on failure."""
    for attempt in range(1, retries+1):
        try:
            r = requests.post(url, files=files, timeout=600)
            if r.status_code == 200:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True
            else:
                print(f"[WARN] {url} status {r.status_code}, attempt {attempt}")
        except Exception as e:
            print(f"[ERROR] {url} failed: {e}")
        time.sleep(wait * attempt)
    return False

def preprocess_patient(patient_id, video_path, out_root):
    """Process one patient video into modalities."""
    tmp = tempfile.mkdtemp()
    # 1. Extract frames
    frame_dir = os.path.join(tmp, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    subprocess.run([
        "python3", "vid_to_frames.py",
        "--input_dir", os.path.dirname(video_path),
        "--output_dir", frame_dir
    ], check=True)

    # zip frames
    patient_zip = os.path.join(tmp, f"{patient_id}.zip")
    with zipfile.ZipFile(patient_zip, "w") as zf:
        for f in sorted(glob.glob(os.path.join(frame_dir, "*.png"))):
            zf.write(f, arcname=os.path.basename(f))

    # 2. gmyolo (gmflow + silhouettes)
    gmflow_zip = os.path.join(tmp, f"{patient_id}_gmflow.zip")
    if safe_request(GMFLOW_URL, {"file": open(patient_zip, "rb")}, gmflow_zip):
        try:
            with zipfile.ZipFile(gmflow_zip) as zf:
                for name in zf.namelist():
                    if name.startswith("cropped/"):
                        dst = os.path.join(out_root, "gmflow", patient_id)
                    elif name.startswith("silhouette/"):
                        dst = os.path.join(out_root, "silhouette", patient_id)
                    else:
                        continue
                    os.makedirs(dst, exist_ok=True)
                    zf.extract(name, tmp)
                    shutil.move(os.path.join(tmp, name),
                                os.path.join(dst, os.path.basename(name)))
        except Exception as e:
            print(f"[WARN] GMFlow unzip failed: {e}")

    # 3. densepose
    densepose_zip = os.path.join(tmp, f"{patient_id}_densepose.zip")
    if safe_request(DENSEPOSE_URL, {"archive": open(patient_zip, "rb")}, densepose_zip):
        try:
            with zipfile.ZipFile(densepose_zip) as zf:
                dst = os.path.join(out_root, "densepose", patient_id)
                os.makedirs(dst, exist_ok=True)
                zf.extractall(dst)
        except Exception as e:
            print(f"[WARN] DensePose unzip failed: {e}")

    #
    # 4. alphapose
    alphapose_zip = os.path.join(tmp, f"{patient_id}_alphapose.zip")
    alphapose_dir = os.path.join(out_root, "alphapose_csv")
    os.makedirs(alphapose_dir, exist_ok=True)

    if safe_request(ALPHAPOSE_URL, {"file": open(video_path, "rb")}, alphapose_zip):
        try:
            with zipfile.ZipFile(alphapose_zip) as zf:
                cand = [n for n in zf.namelist() if n.endswith(".csv")]
                if cand:
                    zf.extract(cand[0], alphapose_dir)
                    os.rename(os.path.join(alphapose_dir, cand[0]),
                              os.path.join(alphapose_dir, f"{patient_id}.csv"))
        except Exception as e:
            print(f"[alphapose] failed to unpack {patient_id}: {e}")
    else:
        print(f"[INFO] Alphapose missing for {patient_id}")

def preprocess_all(videos_dir, out_root):
    os.makedirs(out_root, exist_ok=True)
    vids = glob.glob(os.path.join(videos_dir, "*", "*.mp4"))
    for v in vids:
        pid = os.path.basename(os.path.dirname(v))
        print(f"Processing {pid}...")
        try:
            preprocess_patient(pid, v, out_root)
        except Exception as e:
            print(f"[ERROR] {pid} failed: {e}")


# ----------------------------- Training -----------------------------

def train_pipeline(prep_dir, labels_csv, save_dir, use_alphapose=True):
    y_table = pd.read_csv(labels_csv)[["ID","Age"]]
    preds_all = []

    # train each video modality
    for mod in ["silhouette", "gmflow", "densepose"]:
        mdir = os.path.join(prep_dir, mod)
        model, preds = train_movinet_on_modality(mdir, y_table, save_dir=save_dir)
        if preds: preds_all.append((mod, preds))

    # alphapose
    alphapose_preds = {}
    if use_alphapose:
        rf, ap_preds = load_alphapose_rf(os.path.join(prep_dir,"alphapose_csv"), y_table)
        if ap_preds:
            alphapose_preds = ap_preds
            os.makedirs(os.path.join(save_dir,"alphapose"), exist_ok=True)
            pd.DataFrame({"ID":list(ap_preds.keys()), "pred_alphapose":list(ap_preds.values())}) \
              .to_csv(os.path.join(save_dir,"alphapose","predictions.csv"), index=False)
            joblib.dump(rf, os.path.join(save_dir,"alphapose","rf.joblib"))

    # fusion
    ids_all = y_table["ID"].tolist()
    fusion_df = pd.DataFrame({"ID": ids_all}).merge(y_table,on="ID",how="left")
    for mod,preds in preds_all:
        fusion_df[f"pred_{mod}"] = fusion_df["ID"].map(preds)
    if alphapose_preds:
        fusion_df["pred_alphapose"] = fusion_df["ID"].map(alphapose_preds)
    fusion_df = fusion_df.dropna(subset=[c for c in fusion_df.columns if c.startswith("pred_")], how="all")

    X = fusion_df[[c for c in fusion_df.columns if c.startswith("pred_")]].to_numpy()
    y = fusion_df["Age"].to_numpy()
    Xtr,Xva,ytr,yva = train_test_split(X,y,test_size=0.2,random_state=42)
    xgb = XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.05)
    xgb.fit(Xtr,ytr)
    print(f"Fusion MAE: {mean_absolute_error(yva, xgb.predict(Xva)):.3f}")
    joblib.dump({"model":xgb,"columns":[c for c in fusion_df.columns if c.startswith('pred_')]},
                os.path.join(save_dir,"fusion_model.joblib"))


# ----------------------------- Main -----------------------------

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--save_dir", default="results_full")
    args = ap.parse_args()

    set_seed(27)
    prep_dir = os.path.join(args.save_dir,"preprocessed")
    preprocess_all(args.videos_dir, prep_dir)
    train_pipeline(prep_dir, args.labels_csv, args.save_dir)
