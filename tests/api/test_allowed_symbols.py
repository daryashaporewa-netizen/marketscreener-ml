from __future__ import annotations

import json

import pytest

from src.service.app import create_app
from src.service.config import MODE_STUB
from src.service.validation import load_allowed_symbols
from tests.api.conftest import make_settings

pytestmark = [pytest.mark.contract]


def _settings(**over):
    base = make_settings(MODE_STUB)
    return type(base)(**{**base.__dict__, **over})


def _auditor_manifest(tmp_path):
    """Формат реального dataset-manifest.json (#51): числа, не список имён."""
    p = tmp_path / "dataset-manifest.json"
    p.write_text(json.dumps({
        "manifest_version": "1.0.0",
        "status": "OK",
        "files": 5698,
        "symbols": 243,
        "rows_total": 8184077,
        "symbols_missing_days": {"ASTR": ["2026-10-16"], "ZEC": ["2026-10-28"]},
    }), encoding="utf-8")
    return str(p)


@pytest.mark.unit
def test_auditor_manifest_raises_valueerror_not_typeerror(tmp_path):
    path = _auditor_manifest(tmp_path)
    settings = _settings(allowed_symbols=None, symbols_source=path)
    with pytest.raises(ValueError) as exc:
        load_allowed_symbols(settings)
    assert "ALLOWED_SYMBOLS" in str(exc.value)


@pytest.mark.unit
def test_explicit_allowed_symbols_short_circuits_file(tmp_path):
    path = _auditor_manifest(tmp_path)
    settings = _settings(allowed_symbols=("SYNTH-A",), symbols_source=path)
    assert load_allowed_symbols(settings) == frozenset({"SYNTH-A"})


@pytest.mark.unit
def test_symbols_list_format_is_parsed(tmp_path):
    p = tmp_path / "dm.json"
    p.write_text(json.dumps({"symbols": ["A", "B", "C"]}), encoding="utf-8")
    settings = _settings(allowed_symbols=None, symbols_source=str(p))
    assert load_allowed_symbols(settings) == frozenset({"A", "B", "C"})


@pytest.mark.unit
def test_symbols_dict_format_is_parsed(tmp_path):
    p = tmp_path / "dm.json"
    p.write_text(json.dumps({"instruments": {"A": 1, "B": 2}}), encoding="utf-8")
    settings = _settings(allowed_symbols=None, symbols_source=str(p))
    assert load_allowed_symbols(settings) == frozenset({"A", "B"})


@pytest.mark.unit
def test_files_as_list_of_objects_is_parsed(tmp_path):
    p = tmp_path / "dm.json"
    p.write_text(json.dumps({"files": [{"symbols": ["A"]}, {"symbols": ["B"]}]}),
                 encoding="utf-8")
    settings = _settings(allowed_symbols=None, symbols_source=str(p))
    assert load_allowed_symbols(settings) == frozenset({"A", "B"})


@pytest.mark.unit
def test_missing_source_and_no_env_is_valueerror(tmp_path):
    settings = _settings(allowed_symbols=None, symbols_source=str(tmp_path / "нет.json"))
    with pytest.raises(ValueError) as exc:
        load_allowed_symbols(settings)
    assert "ALLOWED_SYMBOLS" in str(exc.value)


@pytest.mark.service
def test_require_allowlist_refuses_without_allowlist(tmp_path):
    from src.service.app import _require_allowlist
    path = _auditor_manifest(tmp_path)
    settings = _settings(allowed_symbols=None, symbols_source=path)
    with pytest.raises(RuntimeError) as exc:
        _require_allowlist(settings)
    msg = str(exc.value)
    assert "не запускается" in msg
    assert "ALLOWED_SYMBOLS" in msg


@pytest.mark.service
def test_require_allowlist_passes_with_explicit_allowlist(tmp_path):
    from src.service.app import _require_allowlist
    path = _auditor_manifest(tmp_path)
    settings = _settings(allowed_symbols=("SYNTH-A",), symbols_source=path)
    _require_allowlist(settings)


@pytest.mark.service
def test_create_app_does_not_raise_on_auditor_manifest(tmp_path):
    """Регресс: отказ при старте НЕ в create_app — иначе импорт падает."""
    path = _auditor_manifest(tmp_path)
    settings = _settings(allowed_symbols=None, symbols_source=path)
    assert create_app(settings) is not None


@pytest.mark.service
def test_create_app_starts_with_working_manifest(tmp_path):
    p = tmp_path / "dm.json"
    p.write_text(json.dumps({"symbols": ["SYNTH-A"]}), encoding="utf-8")
    settings = _settings(allowed_symbols=None, symbols_source=str(p))
    assert create_app(settings) is not None
