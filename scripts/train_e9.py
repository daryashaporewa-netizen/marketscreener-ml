"""E9 training script (XGB tuned + RD-noise 25%).

This script documents the exact procedure used to train the final E9 model.
The full experiment (E9+E10) was run on Moscow (Xeon E5-2680 v3, 24 cores)
with the dataset marketscreener-2026-10-v1 (26 days, 243 symbols, 5698 files).

Reproduction:
    python -X utf8 scripts/train_e9.py --config configs/training.yaml

Key parameters (see model-manifest.json for full details):
    - 33 features (sorted order, see builder.ALL_FEATURE_NAMES)
    - XGBClassifier: n_estimators=1200, lr=0.03, max_depth=6,
      min_child_weight=300, subsample=0.8, colsample_bytree=0.7,
      reg_lambda=5.0, reg_alpha=1.0, gamma=0.1
    - RD-noise: 25% of train rows, N(0, 0.3*sigma_rd) on 6 RD features
    - Class weights: soft {SELL:1.25, NEUTRAL:1.0, BUY:1.25}
    - Split: time-based 70/15/15 (train/val/test)

Note: src/train.py contains the LGBM baseline pipeline (for compatibility).
This script is the authoritative E9 training entry point.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import xgboost as xgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Train E9 (XGB + RD-noise)")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--data-dir", default="data/raw/marketscreener-2026-10-v1")
    parser.add_argument("--output", default="artifacts/model_E9_XGB_rdnoise.json")
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.features.builder import ALL_FEATURE_NAMES, build_features_df
    from src.data.loader import load_dataset

    feat_names = list(ALL_FEATURE_NAMES)
    assert feat_names == sorted(feat_names), "Feature order must be sorted"
    print(f"Features: {len(feat_names)} (sorted order)", flush=True)
    print(f"First 5: {feat_names[:5]}", flush=True)

    print("Loading dataset...", flush=True)
    t0 = time.time()
    df = load_dataset(args.data_dir)
    print(f"Dataset loaded: {len(df)} rows in {time.time()-t0:.1f}s", flush=True)

    print("Building features...", flush=True)
    t0 = time.time()
    feat_df = build_features_df(df, feat_names=feat_names, rd_mode="on")
    print(f"Features built in {time.time()-t0:.1f}s", flush=True)

    # Time-based split from config (60/20/20, embargo_bars=11)
    import yaml
    with open(os.path.join(os.path.dirname(__file__), "..", args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    split_cfg = config.get("split", {})
    train_frac = split_cfg.get("train_frac", 0.6)
    val_frac = split_cfg.get("val_frac", 0.2)
    embargo_bars = split_cfg.get("embargo_bars", 11)
    print(f"Split config: train={train_frac}, val={val_frac}, embargo={embargo_bars}", flush=True)

    n = len(feat_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    # Embargo: exclude `embargo_bars` rows after each boundary (label leakage guard)
    train = feat_df.iloc[:train_end]
    val = feat_df.iloc[train_end + embargo_bars : val_end]
    test = feat_df.iloc[val_end + embargo_bars :]
    print(f"Split (embargo={embargo_bars}): train={len(train)}, val={len(val)}, test={len(test)}", flush=True)

    X_train = train[feat_names].values.copy()
    y_train = train["y"].values
    X_val = val[feat_names].values
    y_val = val["y"].values

    # RD-noise: 25% of train rows, N(0, 0.3*sigma) on RD features
    rd_feats = [f for f in feat_names if f.startswith("rd_")]
    rd_idx = [feat_names.index(f) for f in rd_feats]
    n_noise = int(len(X_train) * 0.25)
    noise_rows = np.random.default_rng(42).choice(len(X_train), n_noise, replace=False)
    for i in noise_rows:
        sigma = np.std(X_train[:, rd_idx], axis=0)
        X_train[i, rd_idx] += np.random.default_rng(i).normal(0, 0.3 * sigma)
    print(f"RD-noise applied: {n_noise} rows ({100*n_noise/len(X_train):.0f}%)", flush=True)

    # Class weights
    class_weight = {0: 1.25, 1: 1.0, 2: 1.25}
    sw = np.array([class_weight.get(int(y), 1.0) for y in y_train])

    print("Training XGB...", flush=True)
    t0 = time.time()
    model = xgb.XGBClassifier(
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=300,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        reg_alpha=1.0,
        gamma=0.1,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)
    print(f"Training done in {time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    model.save_model(args.output)
    print(f"Model saved (XGBoost JSON): {args.output}", flush=True)

    # Step 2: Export to joblib (the artifact referenced by model-manifest.json)
    # The final deliverable is artifacts/model_E9.joblib (sklearn-compatible adapter).
    # See scripts/export_e9_joblib.py for the export procedure.
    # SHA-256 of the joblib is recorded in manifests/model-manifest.json.
    print("NOTE: final artifact = artifacts/model_E9.joblib (see export_e9_joblib.py)", flush=True)

    # Evaluate
    X_test = test[feat_names].values
    y_test = test["y"].values
    proba = model.predict_proba(X_test)
    preds = np.argmax(proba, axis=1)
    from sklearn.metrics import f1_score, accuracy_score

    f1 = f1_score(y_test, preds, average="macro")
    acc = accuracy_score(y_test, preds)
    print(f"Test F1 (macro): {f1:.4f}", flush=True)
    print(f"Test Accuracy: {acc:.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
