from __future__ import annotations

import json

import pytest

from tests.api.conftest import _load_test_manifest


def _manifest(tmp_path, text):
    p = tmp_path / "model-manifest.json"
    p.write_text(text, encoding="utf-8")
    return str(p), str(tmp_path / "artifacts")


@pytest.mark.parametrize("text", [
    "{не json",
    "[1, 2, 3]",
    json.dumps({"model_version": "x"}),
    json.dumps({"artifact_file": ""}),
    json.dumps({"artifact_file": 42}),
])
def test_bad_manifest_is_explicit_failure(tmp_path, text):
    mp, ad = _manifest(tmp_path, text)
    with pytest.raises(pytest.fail.Exception):
        _load_test_manifest(mp, ad)


def test_valid_manifest_without_binary_skips(tmp_path):
    mp, ad = _manifest(tmp_path, json.dumps({"artifact_file": "model_E9.joblib"}))
    assert _load_test_manifest(mp, ad) is None


def test_valid_manifest_with_binary_returns_manifest(tmp_path):
    ad = tmp_path / "artifacts"
    ad.mkdir()
    (ad / "model_E9.joblib").write_bytes(b"binary")
    mp = tmp_path / "model-manifest.json"
    mp.write_text(json.dumps({"artifact_file": "model_E9.joblib"}), encoding="utf-8")
    assert _load_test_manifest(str(mp), str(ad))["artifact_file"] == "model_E9.joblib"


def test_absent_manifest_is_explicit_failure(tmp_path):
    mp, ad = _manifest(tmp_path, "{}")
    with pytest.raises(pytest.fail.Exception):
        _load_test_manifest(str(tmp_path / "нет.json"), ad)
