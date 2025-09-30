#!/usr/bin/env python3
"""
Train directly from preprocessed modalities:
- MoViNet regressors for silhouette, gmflow, densepose
- RandomForest regressor for AlphaPose CSVs
- XGBoost fusion model

Usage:
  python train_from_preprocessed.py \
    --data_root /workspace/results/preprocessed \
    --labels_csv /workspace/labels.csv \
    --save_dir /workspace/results_pretrained \
    --epochs 12 --batch_size 8 --use_alphapose
"""

import os, argparse
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

from train_gait_minimal import (
    set_seed, train_movinet_on_modality, load_alphapose_rf
)

def main():
    ap = argparse.ArgumentParser("Train from preprocessed data")
    ap.add_argument("--data_root", required=True, help="Root with silhouette/, gmflow/, densepose/, alphapose_csv/")
    ap.add_argument("--labels_csv", required=True, help="CSV with columns: ID,Age")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_frames", type=int, default=20)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--model_id", default="a0")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--normalize_target", action="store_true")
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--use_alphapose", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    # ---------------- Labels ----------------
    y_table = pd.read_csv(args.labels_csv)[["ID","Age"]].copy()

    # ---------------- Per-modality training ----------------
    modality_preds_dicts = []
    for mod in ["silhouette", "gmflow", "densepose"]:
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
        print(f"[{mod}] done. Predictions: {len(preds)}")

    # ---------------- AlphaPose training ----------------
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
            print(f"[alphapose] done. Predictions: {len(ap_preds)}")

    # ---------------- Fusion training ----------------
    print("\n=== Training fusion model (XGBoost) ===")
    ids_all = y_table["ID"].tolist()
    fusion_df = pd.DataFrame({"ID": ids_all})
    fusion_df = fusion_df.merge(y_table, on="ID", how="left")

    for mod, preds in modality_preds_dicts:
        fusion_df[f"pred_{mod}"] = fusion_df["ID"].map(preds)
    if alphapose_preds:
        fusion_df["pred_alphapose"] = fusion_df["ID"].map(alphapose_preds)

    pred_cols = [c for c in fusion_df.columns if c.startswith("pred_")]
    fusion_df = fusion_df.dropna(subset=pred_cols, how="all")

    X = fusion_df[pred_cols].to_numpy()
    y = fusion_df["Age"].to_numpy().astype(float)

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)
    xgb = XGBRegressor(
        n_estimators=600, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="reg:squarederror", tree_method="hist", random_state=42
    )
    xgb.fit(Xtr, ytr)
    yhat = xgb.predict(Xva)
    print(f"[fusion] MAE: {mean_absolute_error(yva, yhat):.3f} (N={len(yva)})")

    joblib.dump({"model": xgb, "columns": pred_cols},
                os.path.join(args.save_dir, "fusion_model.joblib"))
    fusion_df.to_csv(os.path.join(args.save_dir, "fusion_training_table.csv"), index=False)
    print(f"Saved: {args.save_dir}/fusion_model.joblib and fusion_training_table.csv")

if __name__ == "__main__":
    main()
