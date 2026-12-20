
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from src.service.schemas import CLASS_TO_CODE, FEATURE_COLUMNS
from src.service.feature_builder import PlaceholderFeatureBuilder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(ROOT, "artifacts")
MANIFEST_PATH = os.path.join(ROOT, "manifests", "model-manifest.json")

FAKE_MODEL_VERSION = "fake-direction-1m-0"
ARTIFACT_FILE = "fake_direction_1m_0.npz"


def main(artifact_dir: str = ARTIFACT_DIR,
         manifest_path: str = MANIFEST_PATH) -> None:
    os.makedirs(artifact_dir, exist_ok=True)
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)

    builder = PlaceholderFeatureBuilder()
    n_features = len(builder.feature_names)

    rng = np.random.default_rng(7)
    coef = rng.normal(0, 0.3, size=(3, n_features))
    intercept = np.zeros(3)

    artifact_path = os.path.join(artifact_dir, ARTIFACT_FILE)
    np.savez(
        artifact_path,
        coef=coef,
        intercept=intercept,
        feature_names=np.array(builder.feature_names),
        classes=np.array([-1, 0, 1]),
        library_version=np.str_(np.__version__),
    )

    with open(artifact_path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()

    manifest = {
        "model_version": FAKE_MODEL_VERSION,
        "artifact_file": ARTIFACT_FILE,
        "sha256": sha,
        "format": "npz_linear",
        "feature_schema_version": builder.schema_version,
        "label_definition_version": "fake-ld-0",
        "dataset_manifest_hash": "sha256:fake",
        "timeframe": "1m",
        "lookbackSteps": 64,
        "feature_order": list(builder.feature_names),
        "input_columns": list(FEATURE_COLUMNS),
        "classes": CLASS_TO_CODE,
        "library": "numpy",
        "library_version": np.__version__,
        "_note": "тестовый артефакт, не боевая модель",
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"Артефакт: {artifact_path}")
    print(f"Манифест: {manifest_path}")
    print(f"SHA-256:  {sha}")
    print("Теперь можно запустить сервис в режиме real: PREDICTOR_MODE=real")


if __name__ == "__main__":
    main()
