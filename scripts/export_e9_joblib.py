"""Export E9 (XGB RD-noise) model to joblib with sklearn-compatible adapter.
FIX 19.12: feature_names_in_ = sorted order (matching training order).
"""
import sys, os, hashlib, json
sys.path.insert(0, r"C:\msml\code")
os.chdir(r"C:\msml\code")

import numpy as np
import joblib
import xgboost as xgb

ARTIFACTS = r"C:\msml\artifacts"
MANIFESTS = r"C:\msml\manifests"
MODEL_FILE = os.path.join(ARTIFACTS, "model_E9_XGB_rdnoise.json")
OUTPUT = os.path.join(ARTIFACTS, "model_E9.joblib")

# Use the builder's sorted order (matching training)
from src.features.builder import ALL_FEATURE_NAMES
FEATURE_NAMES = list(ALL_FEATURE_NAMES)
assert FEATURE_NAMES == sorted(FEATURE_NAMES), "FEATURE_NAMES must be sorted"
print(f"Feature order: sorted ({len(FEATURE_NAMES)} features)", flush=True)
print(f"First 5: {FEATURE_NAMES[:5]}", flush=True)

class XGBAdapter:
    """Sklearn-compatible adapter for XGBoost XGBClassifier."""
    def __init__(self, model, feature_names):
        self._model = model
        self.feature_names_in_ = feature_names
        self.classes_ = np.array([-1, 0, 1])
    
    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        proba = self._model.predict_proba(X)
        return proba
    
    def predict(self, X):
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]

# Load XGB model
print("Loading E9 XGB model...", flush=True)
model = xgb.XGBClassifier()
model.load_model(MODEL_FILE)
print(f"Model loaded: {model.get_params().get('n_estimators', 'N/A')} trees", flush=True)

# Create adapter
adapter = XGBAdapter(model, FEATURE_NAMES)

# Test
X_test = np.random.randn(5, len(FEATURE_NAMES))
proba = adapter.predict_proba(X_test)
preds = adapter.predict(X_test)
print(f"Test predict_proba shape: {proba.shape}", flush=True)
print(f"Test predict: {preds}", flush=True)
print(f"Classes: {adapter.classes_}", flush=True)

# Save
joblib.dump(adapter, OUTPUT)
print(f"Saved: {OUTPUT}", flush=True)

# SHA-256
sha = hashlib.sha256()
with open(OUTPUT, "rb") as f:
    for chunk in iter(lambda: f.read(8192), b""):
        sha.update(chunk)
sha_hex = sha.hexdigest()
print(f"SHA-256: {sha_hex}", flush=True)

# Write manifest
manifest = {
    "model_version": "1.2.0-E9",
    "model_type": "xgboost.XGBClassifier",
    "format": "joblib",
    "artifact": "model_E9.joblib",
    "sha256": sha_hex,
    "feature_names": FEATURE_NAMES,
    "n_features": len(FEATURE_NAMES),
    "feature_version": "1.0.1",
    "label_version": "1.1.0",
    "config_version": "1.1.0",
    "rd_mode": "on",
    "rd_training": "noise_25pct_sigma_0.3",
    "class_weight": "soft {1.25, 1.0, 1.25}",
    "hyperparameters": {
        "n_estimators": 1200,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 300,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 5.0,
        "reg_alpha": 1.0,
        "gamma": 0.1,
    },
    "metrics": {
        "macro_f1": 0.5078,
        "false_switch": 0.5505,
        "delay_mean": 5.21,
        "neutral_recall": 0.6705,
        "rd_noise_stress_f1": 0.4663,
        "rd_noise_stress_delta_pp": -4.15,
        "rd_zero_stress_f1": 0.3944,
        "rd_zero_stress_delta_pp": -11.34,
    },
    "classes": {"SELL_HOLD": -1, "NEUTRAL": 0, "BUY_HOLD": 1},
    "contract_version": "model-window-64x6-v1",
    "schema_version": "1.0.1",
    "notes": "RD-noise training: 25% of train rows with N(0, 0.3*sigma) noise on RD features. feature_names_in_ = sorted order (matching training).",
}
manifest_path = os.path.join(MANIFESTS, "model-manifest-E9.json")
with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
print(f"Manifest: {manifest_path}", flush=True)
print("DONE", flush=True)
