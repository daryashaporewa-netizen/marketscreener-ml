"""ML-05: обучение модели (LightGBM, CPU) + ML-07: артефакт и model-manifest.

CLI:
    python -m src.train --data fixtures/data/synthetic_1m.csv \
        --model-out artifacts/model_direction.txt

Правила: seed зафиксирован; выбор модели — только на val (test не используется);
артефакт версионированный (model-manifest.json), передаётся API по интерфейсу
ML->API (docs/contracts.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from lightgbm import LGBMClassifier

from src.data.loader import load_csv, load_dataset
from src.data.validation import validate
from src.features.builder import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    active_feature_names,
    build_features_df,
)
from src.labels.direction import (
    DEFAULT_LABEL_MODE,
    LABEL_MODES,
    LABEL_VERSION,
    make_direction_labels,
)
from src.split import time_split

MODEL_VERSION = "1.1.0"

# Схемы взвешивания классов (классы: 0=SELL_HOLD, 1=NEUTRAL, 2=BUY_HOLD).
# "soft" = {1.25, 1.0, 1.25} — мягче balanced, чинит under-prediction NEUTRAL
# (сабсемпл: +3.6 п.п. macro F1 vs balanced). Дефолт "balanced" (текущая модель).
CLASS_WEIGHT_SCHEMES: dict = {
    "balanced": "balanced",
    "soft": {0: 1.25, 1: 1.0, 2: 1.25},
    "none": None,
}


def _load_config(path: str = "configs/training.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


DEFAULT_LABELS_PARQUET = Path("data/processed/labels_direction_1m.parquet")


def _resolve_labels_path(labels_path: str | None) -> str | None:
    if labels_path is None:
        return str(DEFAULT_LABELS_PARQUET) if DEFAULT_LABELS_PARQUET.exists() else None
    return labels_path if Path(labels_path).exists() else None


def _label_source(labels_path: str | None) -> str:
    p = _resolve_labels_path(labels_path)
    return f"parquet:{p}" if p else "internal:src/labels/direction.py"


def _load_labels(
    df: pd.DataFrame,
    labels_path: str | None,
    cfg: dict | None = None,
    label_mode: str = DEFAULT_LABEL_MODE,
) -> pd.DataFrame:
    """Источник меток: parquet коллеги (DATA-04/05) при наличии, иначе
    внутренний генератор (fixtures/fallback). Схема вывода совпадает со схемой
    make_direction_labels (инструмент, timestamp, label, label_available_timestamp,
    horizon_bars, label_version)."""
    p = _resolve_labels_path(labels_path)
    if p:
        lab = pd.read_parquet(p)
        if "target" in lab.columns and "label" not in lab.columns:
            lab = lab.rename(columns={"target": "label"})
        lab["label"] = lab["label"].astype(float)
        lab = lab[["instrument", "timestamp", "label", "label_available_timestamp"]]
        cfg = cfg or _load_config()
        lab["horizon_bars"] = cfg["labels"]["horizon_bars"]
        lab["label_version"] = LABEL_VERSION
        return lab
    params = LABEL_MODES[label_mode]
    return make_direction_labels(
        df,
        deadband=params["deadband"],
        stability_mode=params["stability_mode"],
        label_version=params["label_version"],
    )


def prepare_dataset(
    data_path: str,
    labels_path: str | None = None,
    label_mode: str = DEFAULT_LABEL_MODE,
    feat_names: list[str] | None = None,
    rd_mode: str = "on",
) -> tuple[pd.DataFrame, str]:
    """Данные -> метки -> признаки (единая подготовка для train/evaluate).

    data_path: путь к одному CSV (fixtures) или к корню пакета данных
    (общая структура data/raw/<dataset>/raw, см. src/data/loader.load_dataset).
    labels_path: parquet с метками (DATA-04/05); None = автодетект
    data/processed/labels_direction_1m.parquet, иначе внутренний генератор.
    label_mode: "v1.1.0" (правила DATA, по умолчанию) или "v1.0.1" (базлайн A/B).
    feat_names: активный набор признаков (active_feature_names по config). Если
    содержит extended-признаки (beyond base 23) — строки с NaN в них (окна < 64
    бара) отбрасываются: extended-признаки определены только для полных окон.
    """
    p = Path(data_path)
    loaded = load_dataset(p) if p.is_dir() else load_csv(p)
    rep = validate(loaded.df)
    if not rep.ok:
        raise SystemExit(f"data validation failed: {rep.fatal}")
    labels = _load_labels(loaded.df, labels_path, label_mode=label_mode)
    feats = build_features_df(loaded.df, rd_mode=rd_mode)
    m = labels.merge(feats, on=["instrument", "timestamp"], how="inner").dropna(subset=["label"])
    if feat_names:
        ext_cols = [c for c in feat_names if c not in FEATURE_NAMES]
        if ext_cols:
            m = m.dropna(subset=ext_cols)
    m["y"] = m["label"].astype(int) + 1  # -1,0,1 -> 0,1,2
    return (
        m.sort_values(["instrument", "timestamp"], kind="mergesort").reset_index(drop=True),
        _label_source(labels_path),
    )


def train_model(
    data_path: str,
    cfg: dict | None = None,
    labels_path: str | None = None,
    label_mode: str = DEFAULT_LABEL_MODE,
    rd_mode: str = "on",
    class_weight: str | None = None,
) -> LGBMClassifier:
    cfg = cfg or _load_config()
    feat_names = active_feature_names(cfg["features"].get("extended", "none"), rd_mode)
    m, _ = prepare_dataset(
        data_path, labels_path, label_mode, feat_names=feat_names, rd_mode=rd_mode
    )
    splits = time_split(
        m,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        embargo_bars=cfg["split"]["embargo_bars"],
    )
    train, val = splits["train"], splits["val"]
    mc = cfg["model"]
    cw = CLASS_WEIGHT_SCHEMES[class_weight] if class_weight else mc["class_weight"]
    model = LGBMClassifier(
        n_estimators=mc["n_estimators"],
        learning_rate=mc["learning_rate"],
        num_leaves=mc["num_leaves"],
        min_child_samples=mc["min_child_samples"],
        class_weight=cw,
        random_state=mc["seed"],
        n_jobs=mc.get("n_jobs", 2),
        verbose=-1,
    )
    model.fit(
        train[feat_names],
        train["y"],
        eval_set=[(val[feat_names], val["y"])],
        eval_metric="multi_logloss",
    )
    return model


def save_model(
    model: LGBMClassifier,
    model_out: str,
    manifest_out: str,
    data_path: str,
    label_source: str = "internal:src/labels/direction.py",
    cfg: dict | None = None,
    label_mode: str = DEFAULT_LABEL_MODE,
    rd_mode: str = "on",
    class_weight: str | None = None,
) -> dict:
    cfg = cfg or _load_config()
    out = Path(model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out))
    manifest = {
        "manifest_version": "1.0.0",
        "model": "direction-state 1m (part 1)",
        "model_version": MODEL_VERSION,
        "algorithm": "lightgbm.LGBMClassifier",
        "feature_version": FEATURE_VERSION,
        "feature_names": list(model.booster_.feature_name()),
        "features_extended": cfg["features"].get("extended", "none"),
        "rd_mode": rd_mode,
        "class_weight": (
            CLASS_WEIGHT_SCHEMES[class_weight] if class_weight else cfg["model"]["class_weight"]
        ),
        "label_mode": label_mode,
        "label_version": LABEL_MODES[label_mode]["label_version"],
        "label_source": label_source,
        "label_definition": "manifests/label-definition.json",
        "dataset": str(data_path),
        "dataset_manifest": "manifests/dataset-manifest.json",
        "split": (
            "time-based per instrument, embargo="
            f"{cfg['split']['embargo_bars']} bars (configs/training.yaml)"
        ),
        "classes": {0: "SELL_HOLD", 1: "NEUTRAL", 2: "BUY_HOLD"},
        "artifact": str(out),
    }
    with Path(manifest_out).open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument(
        "--labels", default=None, help="parquet с метками (DATA-04/05); по умолчанию автодетект"
    )
    p.add_argument(
        "--label-mode",
        default=DEFAULT_LABEL_MODE,
        choices=sorted(LABEL_MODES),
        help="правила меток: v1.1.0 (пайплайн DATA) или v1.0.1 (базлайн A/B)",
    )
    p.add_argument("--model-out", default="artifacts/model_direction.txt")
    p.add_argument("--manifest-out", default="manifests/model-manifest.json")
    p.add_argument(
        "--extended",
        default=None,
        choices=["none", "window", "full"],
        help="набор признаков: none (23 base, дефолт), window (30), full (33); "
        "переопределяет features.extended в config",
    )
    p.add_argument(
        "--rd-mode",
        default="on",
        choices=["on", "off", "lag1", "robust"],
        help="WS-2 A/B по rd_value: on (33 feat, rd[t], дефолт), off (27 feat, без RD), "
        "lag1 (33 feat, RD с лагом 1 бар), robust (29 feat, только lag-робастные rd_z_64/rd_sign)",
    )
    p.add_argument(
        "--class-weight",
        default=None,
        choices=sorted(CLASS_WEIGHT_SCHEMES),
        help="схема взвешивания классов: balanced (дефолт, из config), "
        "soft ({1.25,1,1.25}, фикс under-prediction NEUTRAL), none",
    )
    a = p.parse_args()
    cfg = _load_config()
    if a.extended:
        cfg["features"]["extended"] = a.extended
    model = train_model(
        a.data,
        cfg,
        labels_path=a.labels,
        label_mode=a.label_mode,
        rd_mode=a.rd_mode,
        class_weight=a.class_weight,
    )
    save_model(
        model,
        a.model_out,
        a.manifest_out,
        a.data,
        _label_source(a.labels),
        cfg,
        a.label_mode,
        rd_mode=a.rd_mode,
        class_weight=a.class_weight,
    )
    src = _label_source(a.labels)
    cw_desc = a.class_weight if a.class_weight else cfg["model"]["class_weight"]
    print(
        f"model saved: {a.model_out} (labels: {src}, mode: {a.label_mode}, "
        f"rd: {a.rd_mode}, class_weight: {cw_desc})"
    )


if __name__ == "__main__":
    main()
