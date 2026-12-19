"""Общие fixture'ы pytest: синтетические данные + обученная на них модель."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.loader import load_csv
from src.data.validation import validate
from src.train import train_model

REPO = Path(__file__).parent.parent
DATA_CSV = REPO / "fixtures" / "data" / "synthetic_1m.csv"
WINDOWS_JSON = REPO / "fixtures" / "windows.json"
ARTIFACTS = REPO / "artifacts" / "test"
MODEL_OUT = ARTIFACTS / "model_direction.txt"


@pytest.fixture(scope="session")
def loaded():
    ld = load_csv(DATA_CSV)
    rep = validate(ld.df)
    assert rep.ok, rep.as_dict()
    return ld


@pytest.fixture(scope="session")
def windows():
    return json.loads(WINDOWS_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def model():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    m = train_model(str(DATA_CSV))
    m.booster_.save_model(str(MODEL_OUT))
    return m
