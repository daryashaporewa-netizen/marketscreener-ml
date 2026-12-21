
from __future__ import annotations

import json
import os
import runpy
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.service.app import create_app
from src.service.config import Settings, MODE_REAL, MODE_STUB

FIXTURES_DIR = os.path.join(ROOT, "fixtures")
MANIFEST_PATH = os.path.join(FIXTURES_DIR, "manifest.json")
ARTIFACT_DIR = os.path.join(ROOT, "artifacts")
MODEL_MANIFEST = os.path.join(ROOT, "manifests", "model-manifest.json")

NOW_MS = 1_769_999_900_000 + 64 * 60_000 + 10_000


def _ensure_fixtures() -> None:
    index_path = os.path.join(FIXTURES_DIR, "manifest.json")
    if not os.path.exists(index_path):
        from fixtures.generate import write_fixtures
        write_fixtures()


def _ensure_fake_artifact() -> None:
    if not os.path.exists(MODEL_MANIFEST):
        script = os.path.join(ROOT, "scripts", "make_fake_artifact.py")
        runpy.run_path(script, run_name="__main__")


def _load_test_manifest(manifest_path: str = MODEL_MANIFEST,
                        artifact_dir: str = ARTIFACT_DIR) -> dict | None:
    """Манифест для тестов: ошибка поставки vs отсутствие закрытого артефакта."""
    if not os.path.exists(manifest_path):
        pytest.fail(f"манифест модели отсутствует: {manifest_path}")
    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            mf = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        pytest.fail(f"манифест модели невалиден: {type(exc).__name__}: {exc}")
    if not isinstance(mf, dict):
        pytest.fail(f"манифест модели не объект: {type(mf).__name__}")
    name = mf.get("artifact_file")
    if not isinstance(name, str) or not name:
        pytest.fail(f"манифест модели без корректного artifact_file: {name!r}")
    if not os.path.exists(os.path.join(artifact_dir, name)):
        return None
    return mf


def _load_manifest_index() -> dict:
    _ensure_fixtures()
    with open(MANIFEST_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session")
def fixtures_index() -> dict:
    return _load_manifest_index()


@pytest.fixture(scope="session")
def synth_symbols() -> tuple[str, ...]:
    return tuple(_load_manifest_index()["symbols"])


def make_settings(mode: str = MODE_STUB, *,
                  require_closed: bool = True,
                  require_timestamps: bool = False,
                  max_age_ms: int = 900_000,
                  clock_skew_ms: int = 0,
                  rd_lag_ms: int = 0,
                  trust_source_ready: bool = True) -> Settings:
    symbols = _load_manifest_index()["symbols"]
    return Settings(
        host="127.0.0.1",
        port=8080,
        log_level="WARNING",
        log_format="json",
        predictor_mode=mode,
        artifact_dir=ARTIFACT_DIR,
        model_manifest=MODEL_MANIFEST,
        schema_version="internal-1m/1",
        symbols_source="",
        allowed_symbols=tuple(symbols),
        max_window_age_ms=max_age_ms,
        clock_skew_ms=clock_skew_ms,
        rd_lag_ms=rd_lag_ms,
        require_closed_confirmation=require_closed,
        trust_source_ready=trust_source_ready,
        require_explicit_timestamps=require_timestamps,
        latency_budget_ms=100_000,
        state_dir=".state",
    )


@pytest.fixture
def stub_settings() -> Settings:
    return make_settings(MODE_STUB)


@pytest.fixture
def real_settings() -> Settings:
    if _load_test_manifest() is None:
        pytest.skip("реальный артефакт модели недоступен: artifacts/ не в git "
                    "(NDA, закрытый канал ML-07)")
    return make_settings(MODE_REAL)


@pytest.fixture
def stub_client(stub_settings) -> TestClient:
    app = create_app(stub_settings, now_fn=lambda: NOW_MS)
    return TestClient(app)


@pytest.fixture
def real_client(real_settings) -> TestClient:
    app = create_app(real_settings, now_fn=lambda: NOW_MS)
    return TestClient(app)


def load_fixture(name: str) -> dict:
    _ensure_fixtures()
    with open(os.path.join(FIXTURES_DIR, name), "r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="session", autouse=True)
def _bootstrap_generated_files():
    _ensure_fixtures()
    _ensure_fake_artifact()


@pytest.fixture
def now_ms() -> int:
    return NOW_MS
