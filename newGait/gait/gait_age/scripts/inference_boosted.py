
#!/usr/bin/env python3
import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_hub as hub
import joblib
import cv2
from typing import Dict, List, Tuple, Optional

# -------------------- MoViNet wrapper --------------------

class MoviNetFeatureExtractor(tf.keras.layers.Layer):
    def __init__(self, model_url):
        super().__init__()
        self.movinet = hub.load(model_url)

    def call(self, inputs):
        return self.movinet({"image": inputs})


def create_movinet(model_id: str, img_size=224, num_frames=20, lr=1e-3, units=512) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(num_frames, img_size, img_size, 3), name="image")
    movinet_url = f"https://tfhub.dev/tensorflow/movinet/{model_id}/base/kinetics-600/classification/3"
    x = MoviNetFeatureExtractor(movinet_url)(inputs)
    x = tf.keras.layers.Dense(units, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="linear")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse", metrics=["mae"])
    return model


def _pick_frames(files: List[str], num_frames: int) -> List[str]:
    files = sorted(files)
    if len(files) == 0:
        return []
    if len(files) < num_frames:
        files = files + [files[-1]] * (num_frames - len(files))
    step = max(1, len(files) // num_frames)
    return [files[i * step] for i in range(num_frames)]


def predict_movinet_dir(model: tf.keras.Model, modality_dir: str, num_frames: int, img_size: int) -> Dict[str, float]:
    """
    modality_dir contains <patient_id>/frame*.png
    Returns {patient_id: scalar_pred}
    """
    out: Dict[str, float] = {}
    for patient_id in sorted(os.listdir(modality_dir)):
        pdir = os.path.join(modality_dir, patient_id)
        if not os.path.isdir(pdir):
            continue
        files = [f for f in os.listdir(pdir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if not files:
            continue
        chosen = _pick_frames(files, num_frames)
        frames = []
        valid = True
        for f in chosen:
            img = cv2.imread(os.path.join(pdir, f))
            if img is None:
                valid = False
                break
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img.astype(np.float32) / 255.0)
        if not valid or len(frames) != num_frames:
            continue
        video = np.expand_dims(np.stack(frames, axis=0), axis=0)  # (1,T,H,W,3)
        pred = float(model.predict(video, verbose=0).squeeze())
        out[patient_id] = pred
    return out


# -------------------- AlphaPose features (robust) --------------------

def _build_alphapose_features(csv_path: str, expected_len: int) -> Optional[np.ndarray]:
    """
    Build a fixed-length feature vector to match the trained RF's n_features_in_.
    Robust parsing: coerce strings like "[0.0]" → 0.0 to avoid NaNs.

    Strategy:
      - Coerce columns to numeric: keypoint, x, y, score, person_id (drop bad rows)
      - Find dominant person_id (most rows), operate on that subset
      - Choose K so that D (expected_len) is either 3*K (mean only) or 6*K (mean+std)
      - Compute per-keypoint (x,y,score) mean (and std if required), concat in fixed order
    """
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)

    needed = {"frame", "keypoint", "x", "y", "score", "person_id"}
    if not needed.issubset(df.columns):
        # Can't build features; columns missing
        return None

    # ---- robust numeric coercion ----
    def _num_clean(v):
        # turn things like "[0.0]" or "0.0" into float
        try:
            return float(str(v).strip().strip("[]"))
        except Exception:
            return np.nan

    for c in ["keypoint", "x", "y", "score", "person_id"]:
        df[c] = df[c].map(_num_clean)

    # Drop rows without numeric info
    df = df.dropna(subset=["keypoint", "x", "y", "score"])
    if df.empty:
        return None

    # Normalize types
    df["keypoint"] = df["keypoint"].round().astype(int)
    df["person_id"] = df["person_id"].fillna(0).round().astype(int)

    # Dominant person id
    dom_pid = int(df["person_id"].value_counts().idxmax())
    sub = df[df["person_id"] == dom_pid].copy()
    if sub.empty:
        sub = df  # fallback: use all rows

    # Infer K from expected_len: either 3*K (means) or 6*K (means+std)
    # Try mean+std first, then mean-only.
    possible = []
    for use_std in (True, False):
        denom = 6 if use_std else 3
        if expected_len % denom == 0:
            K = expected_len // denom
            if K > 0:
                possible.append((use_std, K))
    if not possible:
        # Could not match model's expected dimensionality
        return None

    # Try to compute with each option; return the first that matches
    for use_std, K in possible:
        # keys present
        kp_present = sorted(sub["keypoint"].unique().tolist())
        if not kp_present:
            continue

        # If there are fewer than K keypoints, we will zero-pad;
        # if there are more, take the first K indices in ascending order
        # (consistent ordering across runs).
        kp_order = list(range(K))

        feats = []
        for k in kp_order:
            block = sub[sub["keypoint"] == k]
            if block.empty:
                # pad zeros for missing keypoint
                if use_std:
                    feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                else:
                    feats.extend([0.0, 0.0, 0.0])
                continue
            mx = float(block["x"].mean())
            my = float(block["y"].mean())
            ms = float(block["score"].mean())
            if use_std:
                sx = float(block["x"].std(ddof=0)) if block.shape[0] > 1 else 0.0
                sy = float(block["y"].std(ddof=0)) if block.shape[0] > 1 else 0.0
                ss = float(block["score"].std(ddof=0)) if block.shape[0] > 1 else 0.0
                feats.extend([mx, my, ms, sx, sy, ss])
            else:
                feats.extend([mx, my, ms])

        vec = np.asarray(feats, dtype=np.float32)
        if vec.shape[0] == expected_len:
            return vec

    return None


def predict_alphapose_dir(rf, csv_dir: str) -> Dict[str, float]:
    """
    csv_dir contains patient_XXX.csv from AlphaPose service.
    Returns {patient_id: scalar_pred}, skipping patients we can't vectorize.
    """
    out: Dict[str, float] = {}
    exp_len = getattr(rf, "n_features_in_", None)
    for fname in sorted(os.listdir(csv_dir)):
        if not fname.endswith(".csv"):
            continue
        pid = fname[:-4]
        vec = _build_alphapose_features(os.path.join(csv_dir, fname), expected_len=exp_len)
        if vec is None:
            print(f"Skipping {os.path.join(csv_dir, fname)}: could not construct {exp_len}-D feature vector.")
            continue
        pred = float(rf.predict(vec.reshape(1, -1))[0])
        out[pid] = pred
    return out


# -------------------- Utility: assemble fusion table --------------------

def _assemble_rows(patient_ids: List[str], col_to_pred: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    patient_ids: union over all modalities’ patient IDs
    col_to_pred: {"pred_silhouette": {pid: val}, "pred_gmflow": {...}, ...}
    """
    rows = []
    cols = ["ID"] + sorted(col_to_pred.keys())
    for pid in patient_ids:
        row = {"ID": pid}
        for c in col_to_pred:
            row[c] = col_to_pred[c].get(pid, np.nan)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


# -------------------- Main --------------------

def main():
    ap = argparse.ArgumentParser(description="Inference with boosted age regression model")
    ap.add_argument("--data_dir", required=True, help="Root with silhouette/, semantic_segmentation/, optical_flow/, alphapose_csv/")
    ap.add_argument("--model_dir", default="results", help="Directory with saved models")
    ap.add_argument("--num_frames", type=int, default=20)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--model_id", default="a0")
    ap.add_argument("--output_csv", default="boosted_predictions.csv")
    args = ap.parse_args()

    # Load fusion (with columns saved during training)
    fusion_bundle = joblib.load(os.path.join(args.model_dir, "fusion_model.joblib"))
    fusion_model = fusion_bundle["model"]
    fusion_columns: List[str] = fusion_bundle["columns"]  # e.g. ["pred_silhouette", "pred_gmflow", "pred_densepose", "pred_alphapose"]

    # Map data dirs → model subdirs
    #   data: silhouette, optical_flow, semantic_segmentation, alphapose_csv
    #   model: silhouette, gmflow, densepose, alphapose/rf.joblib
    MOVI_MAP: List[Tuple[str, str]] = [
        ("silhouette", "silhouette"),
        ("optical_flow", "gmflow"),
        ("semantic_segmentation", "densepose"),
    ]

    # Collect per-modality predictions
    col_to_pred: Dict[str, Dict[str, float]] = {}

    # MoViNet modalities
    for data_name, model_name in MOVI_MAP:
        pred_col = f"pred_{model_name}"
        data_dir = os.path.join(args.data_dir, data_name)
        ckpt = os.path.join(args.model_dir, model_name, "checkpoint", "model.weights.h5")
        if os.path.isdir(data_dir) and os.path.exists(ckpt):
            print(f"→ Loading MoViNet weights for {model_name} (data: {data_name})")
            model = create_movinet(args.model_id, img_size=args.img_size, num_frames=args.num_frames)
            # Keras will warn about optimizer slot vars; that's fine for inference.
            model.load_weights(ckpt)
            preds = predict_movinet_dir(model, data_dir, num_frames=args.num_frames, img_size=args.img_size)
            col_to_pred[pred_col] = preds
        else:
            print(f"⚠️  Skipping {model_name}: missing data or weights (looked for {data_dir} / {ckpt})")

    # AlphaPose
    alphapose_csv = os.path.join(args.data_dir, "alphapose_csv")
    rf_path = os.path.join(args.model_dir, "alphapose", "rf.joblib")
    if os.path.isdir(alphapose_csv) and os.path.exists(rf_path):
        print("→ Loading AlphaPose RF")
        rf = joblib.load(rf_path)
        ap_preds = predict_alphapose_dir(rf, alphapose_csv)
        col_to_pred["pred_alphapose"] = ap_preds
    else:
        print(f"⚠️  Skipping AlphaPose: missing {alphapose_csv} or {rf_path}")

    # Build union of patient IDs across all modalities
    union_ids = sorted(set(pid for d in col_to_pred.values() for pid in d.keys()))
    df = _assemble_rows(union_ids, col_to_pred)

    # Reorder to fusion_columns (and keep ID first)
    # Also emit a per-modality breakdown CSV.
    out_dir = os.path.dirname(args.output_csv) or "."
    os.makedirs(out_dir, exist_ok=True)

    # Save per-modality breakdown BEFORE fusion
    breakdown_path = os.path.join(out_dir, "per_modality_predictions.csv")
    # Ensure all fusion columns exist
    for c in fusion_columns:
        if c not in df.columns:
            df[c] = np.nan
    df_breakdown = df[["ID"] + fusion_columns].copy()
    df_breakdown.to_csv(breakdown_path, index=False)

    # Now run fusion for rows that have at least one non-NaN feature
    X = df_breakdown[fusion_columns].to_numpy()
    mask_valid = ~np.all(np.isnan(X), axis=1)
    final = []
    for idx, valid in enumerate(mask_valid):
        pid = df_breakdown.iloc[idx]["ID"]
        if not valid:
            continue
        xrow = X[idx].reshape(1, -1)
        # XGBoost handles np.nan directly
        yhat = float(fusion_model.predict(xrow)[0])
        final.append((pid, int(round(yhat))))

    # Save final predictions (existing behavior)
    pred_csv = args.output_csv
    pd.DataFrame(final, columns=["ID", "Predicted_Age"]).to_csv(pred_csv, index=False)
    print(f"\n✅ Predictions saved to {pred_csv}")
    print(f"🧾 Per-modality breakdown saved to {breakdown_path}")

    # Optional verbose printout
    print("\n--- Per-patient feature values (in fusion column order) ---")
    for _, row in df_breakdown.iterrows():
        vals = [row[c] for c in fusion_columns]
        pretty = ", ".join(f"{c}={('NaN' if pd.isna(v) else f'{float(v):.3f}')}" for c in fusion_columns for v in [row[c]])
        print(f"🧩 {row['ID']}: {pretty}")


if __name__ == "__main__":
    main()
