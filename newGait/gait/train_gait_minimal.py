#!/usr/bin/env python3
"""
Minimal multimodal gait trainer (defensive build):
- MoViNet per-modality (silhouette, gmflow, densepose)
- RandomForest on AlphaPose CSVs (optional)
- XGBoost fusion

Hardening:
- Safer tf.data (no boolean filter; replace-bad-sample policy)
- Dataset warm-up (prefetch a few batches & report counts)
- Low TF threading by default
- Use --cpu to rule out GPU/JIT crashes
"""

import os, glob, argparse, warnings
warnings.filterwarnings("ignore")
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import cv2

import tensorflow as tf
import tensorflow_hub as hub
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

# ---------- runtime knobs (smaller default parallelism) ----------
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# ----------------------------- utils -----------------------------

def set_seed(seed=27):
    import random, os
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'


def list_patients(modality_root: str) -> List[str]:
    if not os.path.isdir(modality_root): return []
    cands = []
    for pid in sorted(os.listdir(modality_root)):
        pdir = os.path.join(modality_root, pid)
        if not os.path.isdir(pdir): continue
        imgs = glob.glob(os.path.join(pdir, "*.png")) + glob.glob(os.path.join(pdir, "*.jpg"))
        if len(imgs) >= 3:
            cands.append(pid)
    return cands


def _load_evenly_spaced_frames_py(folder: bytes, num_frames=20, img_size=224) -> np.ndarray:
    folder = folder.decode() if isinstance(folder, (bytes, bytearray)) else str(folder)
    files = sorted(glob.glob(os.path.join(folder, "*.png")) + glob.glob(os.path.join(folder, "*.jpg")))
    out = np.zeros((num_frames, img_size, img_size, 3), dtype=np.float32)
    if len(files) == 0:
        return out
    if len(files) < num_frames:
        files = files + [files[-1]] * (num_frames - len(files))
    step = max(1, len(files) // num_frames)
    picks = [files[i * step] for i in range(num_frames)]
    for i, f in enumerate(picks):
        img = cv2.imread(f)
        if img is None:
            return out
        img = cv2.resize(img, (img_size, img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out[i] = img.astype(np.float32) / 255.0
    return out


def build_movinet(model_id="a0", num_frames=20, img_size=224, lr=1e-3, units=512):
    url = f"https://tfhub.dev/tensorflow/movinet/{model_id}/base/kinetics-600/classification/3"
    inputs = tf.keras.Input(shape=(num_frames, img_size, img_size, 3), name="image")

    class MoviNetFeat(tf.keras.layers.Layer):
        def __init__(self, u): super().__init__(); self.m = hub.load(u)
        def call(self, x): return self.m({"image": x})

    x = MoviNetFeat(url)(inputs)
    x = tf.keras.layers.Dense(units, activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="linear")(x)
    model = tf.keras.Model(inputs, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="mse", metrics=["mae"])
    return model


def _make_dataset(paths, targets, num_frames, img_size, batch_size):
    """
    Safe pipeline:
      - map: load frames via py_function
      - replace-bad-sample (all-zero) with a small epsilon to avoid NaNs
      - no filter (so batch counts are stable)
    """
    AUTOTUNE = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((paths, targets))

    def _mapper(path, y):
        frames = tf.py_function(
            func=lambda p: _load_evenly_spaced_frames_py(p, num_frames, img_size),
            inp=[path],
            Tout=tf.float32,
        )
        frames.set_shape((num_frames, img_size, img_size, 3))
        y = tf.cast(y, tf.float32)

        # if all-zero, add tiny noise (prevents dead-batches)
        is_zero = tf.equal(tf.reduce_sum(tf.abs(frames)), 0.0)
        frames = tf.cond(
            is_zero,
            lambda: frames + tf.random.uniform(tf.shape(frames), maxval=1e-6, dtype=tf.float32),
            lambda: frames,
        )
        return frames, y

    ds = ds.map(_mapper, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(AUTOTUNE)
    opts = tf.data.Options(); opts.deterministic = True
    return ds.with_options(opts)


# ----------------------------- training blocks -----------------------------

def train_movinet_on_modality(modality_dir: str,
                              y_table: pd.DataFrame,
                              num_frames=20, img_size=224, model_id="a0",
                              epochs=15, batch_size=8, lr=1e-3,
                              normalize_target=False,
                              save_dir="results") -> Tuple[Optional[tf.keras.Model], Dict[str, float]]:
    patients = list_patients(modality_dir)
    if not patients:
        print(f"[{os.path.basename(modality_dir)}] no data found; skipping.")
        return None, {}

    df = y_table[y_table["ID"].isin(patients)].copy()
    if df.empty:
        print(f"[{os.path.basename(modality_dir)}] labels missing; skipping.")
        return None, {}

    X_paths = [os.path.join(modality_dir, pid) for pid in df["ID"].tolist()]
    y = df["Age"].to_numpy().astype(np.float32)

    X_train, X_val, y_train, y_val = train_test_split(X_paths, y, test_size=0.2, random_state=42)

    if normalize_target:
        y_min, y_max = y_train.min(), y_train.max()
        y_train_n = (y_train - y_min) / max(1e-8, (y_max - y_min))
        y_val_n   = (y_val   - y_min) / max(1e-8, (y_max - y_min))
    else:
        y_min = y_max = None
        y_train_n, y_val_n = y_train, y_val

    ds_tr = _make_dataset(X_train, y_train_n, num_frames, img_size, batch_size)
    ds_va = _make_dataset(X_val,   y_val_n,   num_frames, img_size, batch_size)

    # ---- dataset warm-up (fail early if broken) ----
    def _peek(ds, n=2):
        n_seen = 0
        for b, (x, t) in enumerate(ds.take(n)):
            n_seen += int(x.shape[0])
        return n_seen

    n_tr = _peek(ds_tr, n=2)
    n_va = _peek(ds_va, n=1)
    print(f"[{os.path.basename(modality_dir)}] warm-up: saw {n_tr} train samples in first 2 batches, {n_va} val samples in first batch")

    if n_tr == 0:
        print(f"[{os.path.basename(modality_dir)}] dataset appears empty after warm-up; skipping.")
        return None, {}

    model = build_movinet(model_id=model_id, num_frames=num_frames, img_size=img_size, lr=lr)
    ckpt_dir = os.path.join(save_dir, os.path.basename(modality_dir), "checkpoint")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "model.weights.h5")

    cbs = [
        tf.keras.callbacks.ModelCheckpoint(filepath=ckpt_path, save_weights_only=True,
                                           monitor="val_loss", mode="min", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    ]

    model.fit(ds_tr, validation_data=ds_va, epochs=epochs, verbose=1, callbacks=cbs)

    # predictions on whole set for fusion
    all_pred: Dict[str, float] = {}
    for p, pid in zip(X_paths, df["ID"].tolist()):
        arr = _load_evenly_spaced_frames_py(p, num_frames=num_frames, img_size=img_size)
        if arr.size == 0 or np.all(arr == 0.0):
            continue
        pred = float(model.predict(arr[None, ...], verbose=0).squeeze())
        if normalize_target:
            pred = pred * (y_max - y_min) + y_min
        all_pred[pid] = pred

    if normalize_target:
        np.savez(os.path.join(ckpt_dir, "norm_params.npz"), y_min=y_min, y_max=y_max)

    model.save_weights(ckpt_path)
    pd.DataFrame({"ID": list(all_pred.keys()),
                  "pred_" + os.path.basename(modality_dir): list(all_pred.values())}) \
        .to_csv(os.path.join(save_dir, os.path.basename(modality_dir), "predictions.csv"), index=False)

    return model, all_pred


def load_alphapose_rf(alphapose_dir: str, y_table: pd.DataFrame) -> Tuple[Optional[RandomForestRegressor], Dict[str, float]]:
    if not os.path.isdir(alphapose_dir):
        print("[alphapose] no directory found; skipping.")
        return None, {}

    rows = []
    for fname in sorted(os.listdir(alphapose_dir)):
        if not fname.endswith(".csv"): continue
        pid = fname[:-4]
        path = os.path.join(alphapose_dir, fname)
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        num = df.select_dtypes(include=[np.number])
        if num.empty: continue
        feat = num.mean(axis=0).to_numpy(dtype=np.float32)
        rows.append((pid, feat))

    if not rows:
        print("[alphapose] no usable CSVs; skipping.")
        return None, {}

    ids = [r[0] for r in rows]
    X = np.stack([r[1] for r in rows], axis=0)
    ydf = y_table[y_table["ID"].isin(ids)]
    if ydf.empty:
        print("[alphapose] labels missing; skipping.")
        return None, {}

    id_to_row = {pid:i for i,pid in enumerate(ids)}
    keep = [(pid, id_to_row[pid]) for pid in ydf["ID"].tolist() if pid in id_to_row]
    if not keep: return None, {}
    idx = [k[1] for k in keep]
    X = X[idx]
    y = ydf["Age"].to_numpy().astype(np.float32)

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=300, random_state=42)
    rf.fit(Xtr, ytr)
    print(f"[alphapose] MAE train: {mean_absolute_error(ytr, rf.predict(Xtr)):.3f}")

    all_pred: Dict[str, float] = {}
    for (pid, _), yhat in zip(keep, rf.predict(X)):
        all_pred[pid] = float(yhat)
    return rf, all_pred


# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser("Minimal gait training")
    ap.add_argument("--data_root", required=True, help="Root with silhouette/, gmflow/, densepose/, alphapose_csv/")
    ap.add_argument("--labels_csv", required=True, help="CSV with columns: ID,Age")
    ap.add_argument("--save_dir", default="results_minimal")
    ap.add_argument("--modalities", default="silhouette,gmflow,densepose",
                    help="comma list among {silhouette,gmflow,densepose}")
    ap.add_argument("--use_alphapose", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_frames", type=int, default=20)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--model_id", default="a0")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--normalize_target", action="store_true")
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--cpu", action="store_true", help="Force CPU (debug GPU/JIT issues)")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    if args.cpu:
        tf.config.set_visible_devices([], "GPU")
        print("[info] Forcing CPU execution")

    y_table = pd.read_csv(args.labels_csv)[["ID", "Age"]].copy()

    # per-modality
    modality_preds_dicts = []
    for mod in [m.strip() for m in args.modalities.split(",") if m.strip()]:
        mod_dir = os.path.join(args.data_root, mod)
        print(f"\n=== Training MoViNet on modality: {mod} (dir={mod_dir}) ===")
        model, preds = train_movinet_on_modality(
            modality_dir=mod_dir,
            y_table=y_table,
            num_frames=args.num_frames,
            img_size=args.img_size,
            model_id=args.model_id,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            normalize_target=args.normalize_target,
            save_dir=args.save_dir
        )
        if preds:
            modality_preds_dicts.append((mod, preds))

    # alphapose
    alphapose_preds = {}
    if args.use_alphapose:
        print("\n=== Training RandomForest on AlphaPose CSVs ===")
        rf, ap_preds = load_alphapose_rf(os.path.join(args.data_root, "alphapose_csv"), y_table)
        if ap_preds:
            alphapose_preds = ap_preds
            ap_out = os.path.join(args.save_dir, "alphapose")
            os.makedirs(ap_out, exist_ok=True)
            pd.DataFrame({"ID": list(ap_preds.keys()), "pred_alphapose": list(ap_preds.values())}) \
              .to_csv(os.path.join(ap_out, "predictions.csv"), index=False)
            joblib.dump(rf, os.path.join(ap_out, "rf.joblib"))

    # fusion
    ids_all = y_table["ID"].tolist()
    fusion_df = pd.DataFrame({"ID": ids_all}).merge(y_table, on="ID", how="left")
    for mod, preds in modality_preds_dicts:
        fusion_df[f"pred_{mod}"] = fusion_df["ID"].map(preds)
    if alphapose_preds:
        fusion_df["pred_alphapose"] = fusion_df["ID"].map(alphapose_preds)

    pred_cols = [c for c in fusion_df.columns if c.startswith("pred_")]
    fusion_df = fusion_df.dropna(subset=pred_cols, how="all")

    X = fusion_df[pred_cols].to_numpy()
    y = fusion_df["Age"].to_numpy().astype(np.float32)

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)
    xgb = XGBRegressor(
        n_estimators=600, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="reg:squarederror", tree_method="hist", random_state=42
    )
    xgb.fit(Xtr, ytr)
    print(f"[fusion] MAE: {mean_absolute_error(yva, xgb.predict(Xva)):.3f} (N={len(yva)})")

    joblib.dump({"model": xgb, "columns": pred_cols},
                os.path.join(args.save_dir, "fusion_model.joblib"))
    fusion_df.to_csv(os.path.join(args.save_dir, "fusion_training_table.csv"), index=False)
    print(f"Saved: {args.save_dir}/fusion_model.joblib and fusion_training_table.csv")


if __name__ == "__main__":
    main()
