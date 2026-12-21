"""Re-evaluate the released E9 model on CPU; does not train or export data."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data.loader import load_csv
from src.data.validation import validate
from src.features.builder import FEATURE_NAMES, build_features_df
from src.labels.direction import DEFAULT_LABEL_MODE, LABEL_MODES, make_direction_labels
from src.service.model_loader import load_artifact
from src.split import time_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path,
                        help="Root of the authorized raw dataset (one CSV per instrument/day)")
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--manifest", default="manifests/model-manifest.json")
    args = parser.parse_args()

    # The loader verifies model version, manifest, and artifact SHA-256.
    model = load_artifact(args.manifest, args.artifact_dir,
                          expected_model_version="1.2.0-E9")
    names = list(model.feature_names)
    extended = [name for name in names if name not in FEATURE_NAMES]
    paths_by_symbol = defaultdict(list)
    for path in sorted(args.data.rglob("*.csv")):
        paths_by_symbol[path.stem].append(path)
    if not paths_by_symbol:
        raise SystemExit("No CSV files found")

    sizes = np.zeros(3, dtype=np.int64)
    targets, predictions = [], []
    params = LABEL_MODES[DEFAULT_LABEL_MODE]
    for symbol, paths in sorted(paths_by_symbol.items()):
        bars = pd.concat([load_csv(path).df for path in paths], ignore_index=True)
        if bars["instrument"].nunique() != 1 or bars["instrument"].iloc[0] != symbol:
            raise ValueError("Expected one instrument per CSV, named by symbol")
        bars = (bars.sort_values(["instrument", "timestamp"], kind="mergesort")
                .drop_duplicates(["instrument", "timestamp"]).reset_index(drop=True))
        if not validate(bars).ok:
            raise ValueError("Input validation failed")

        labels = make_direction_labels(
            bars, deadband=params["deadband"], stability_mode=params["stability_mode"],
            label_version=params["label_version"],
        )
        features = build_features_df(bars, rd_mode="on")
        rows = (labels.merge(features, on=["instrument", "timestamp"], how="inner")
                .dropna(subset=["label"]).dropna(subset=extended))
        rows["y"] = rows["label"].astype(int) + 1
        splits = time_split(rows, train_frac=0.6, val_frac=0.2, embargo_bars=11)
        sizes += [len(splits[key]) for key in ("train", "val", "test")]
        test = splits["test"]
        if not test.empty:
            targets.append(test["y"].to_numpy())
            predictions.append(model.estimator.predict(test[names].to_numpy()) + 1)

    y, pred = np.concatenate(targets), np.concatenate(predictions)
    print("Train/val/test:", *sizes)
    print("Macro F1:", round(f1_score(y, pred, labels=[0, 1, 2],
                                      average="macro", zero_division=0), 6))
    print("Accuracy:", round(accuracy_score(y, pred), 6))
    print("Confusion matrix [SELL, NEUTRAL, BUY]:")
    print(confusion_matrix(y, pred, labels=[0, 1, 2]))


if __name__ == "__main__":
    main()
