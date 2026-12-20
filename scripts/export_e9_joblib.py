"""Export E9 (XGB RD-noise) model to joblib with sklearn-compatible adapter.

Uses XGBAdapter from src.model_adapter (importable module, no __main__ dependency).
Works with relative paths from the project root.

Usage:
    python scripts/export_e9_joblib.py --model artifacts/model_E9_XGB_rdnoise.json \
        --output artifacts/model_E9.joblib --manifest manifests/model-manifest.json
    python scripts/export_e9_joblib.py --model ... --output ... --verify

The --verify flag spawns a separate Python process to confirm the artifact
loads without any __main__ shim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Export E9 model to joblib")
    parser.add_argument("--model", required=True, help="Path to XGBoost model (.json)")
    parser.add_argument("--output", required=True, help="Output joblib path")
    parser.add_argument("--manifest", default=None, help="Optional manifest to update")
    parser.add_argument("--verify", action="store_true", help="Verify in separate process")
    args = parser.parse_args()

    # Resolve to absolute
    model_path = os.path.abspath(args.model)
    output_path = os.path.abspath(args.output)

    if not os.path.exists(model_path):
        print(f"ERROR: model not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    # Import from project
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.model_adapter import XGBAdapter
    from src.features.builder import ALL_FEATURE_NAMES

    import joblib
    import xgboost as xgb

    feature_names = list(ALL_FEATURE_NAMES)
    assert feature_names == sorted(feature_names), "Feature order must be sorted"
    print(f"Features: {len(feature_names)} (sorted)", flush=True)

    # Load XGBoost model
    print(f"Loading: {model_path}", flush=True)
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    print("Model loaded", flush=True)

    # Create adapter (class from src.model_adapter)
    adapter = XGBAdapter(model, feature_names)
    print(f"Adapter: {type(adapter).__module__}.{type(adapter).__name__}", flush=True)

    # Quick test
    X_test = np.random.default_rng(42).standard_normal((3, len(feature_names)))
    proba = adapter.predict_proba(X_test)
    print(f"Test: proba shape={proba.shape}, sum={proba.sum(axis=1)}", flush=True)

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(adapter, output_path)
    print(f"Saved: {output_path}", flush=True)

    # SHA-256
    sha = hashlib.sha256()
    with open(output_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    sha_hex = sha.hexdigest()
    print(f"SHA-256: {sha_hex}", flush=True)

    # Update manifest if provided
    if args.manifest:
        manifest_path = os.path.abspath(args.manifest)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["sha256"] = sha_hex
        manifest["artifact"] = os.path.relpath(output_path, os.path.dirname(manifest_path))
        manifest["format"] = "joblib"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"Manifest updated: {manifest_path}", flush=True)

    # Verify in separate process
    if args.verify:
        print("\n--- VERIFY (separate process) ---", flush=True)
        verify_script = (
            f"import sys, os, joblib, numpy as np; "
            f"sys.path.insert(0, {os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))!r}); "
            f"m = joblib.load({output_path!r}); "
            f"print(f'Loaded: {{type(m).__module__}}.{{type(m).__name__}}'); "
            f"print(f'Features: {{len(m.feature_names_in_)}}'); "
            f"X = np.random.default_rng(0).standard_normal((1, len(m.feature_names_in_))); "
            f"p = m.predict_proba(X); "
            f"print(f'Proba: shape={{p.shape}}, sum={{p.sum():.6f}}'); "
            f"print('VERIFY OK')"
        )
        result = subprocess.run(
            [sys.executable, "-c", verify_script],
            capture_output=True, text=True, timeout=60,
        )
        print(result.stdout, end="")
        if result.returncode != 0:
            print(f"VERIFY FAILED: {result.stderr}", file=sys.stderr)
            sys.exit(1)
        print("Verification passed in clean process.", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
