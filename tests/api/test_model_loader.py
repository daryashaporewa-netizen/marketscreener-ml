from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from src.service import model_loader
from src.service.model_loader import ModelLoadError, load_artifact, sha256_of_file, warmup_check
from src.service.schemas import FEATURE_COLUMNS, Reason
from tests.api.conftest import ARTIFACT_DIR, MODEL_MANIFEST


class _Pair:
    def __init__(self, tmp_path) -> None:
        self.artifact_dir = tmp_path / "artifacts"
        self.artifact_dir.mkdir()
        with open(MODEL_MANIFEST, "r", encoding="utf-8") as fh:
            self.manifest = json.load(fh)
        src = os.path.join(ARTIFACT_DIR, self.manifest["artifact_file"])
        shutil.copy(src, self.artifact_dir / self.manifest["artifact_file"])
        self.manifest_path = tmp_path / "model-manifest.json"
        self.write(self.manifest)

    def write(self, manifest: dict) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False)

    def mutate(self, **changes):
        m = json.loads(json.dumps(self.manifest))
        m.update(changes)
        self.write(m)
        return self

    def load(self, **kwargs):
        return load_artifact(str(self.manifest_path), str(self.artifact_dir), **kwargs)

    def artifact_file(self) -> str:
        return str(self.artifact_dir / self.manifest["artifact_file"])


@pytest.fixture
def pair(tmp_path) -> _Pair:
    return _Pair(tmp_path)


def _expect(reason, fn):
    with pytest.raises(ModelLoadError) as exc:
        fn()
    assert exc.value.reason == reason, f"ожидался {reason}, получен {exc.value.reason}"
    return exc.value


def test_valid_manifest_loads(pair):
    model = pair.load()
    assert model.model_version == pair.manifest["model_version"]
    assert model.feature_schema_version == pair.manifest["feature_schema_version"]
    assert model.format == "npz_linear"
    assert model.classes == (-1, 0, 1)
    assert len(model.feature_names) == len(pair.manifest["feature_order"])


def test_missing_manifest_file_is_model_missing(tmp_path):
    _expect(
        Reason.MODEL_MISSING,
        lambda: load_artifact(str(tmp_path / "нет.json"), str(tmp_path)),
    )


def test_manifest_must_be_json_object(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("[1, 2, 3]", encoding="utf-8")
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: load_artifact(str(p), str(tmp_path)))


def test_broken_json_manifest_is_schema_incompatible(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("{не json", encoding="utf-8")
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: load_artifact(str(p), str(tmp_path)))


@pytest.mark.parametrize("key", [
    "model_version", "artifact_file", "format", "feature_schema_version",
])
def test_missing_required_key_refuses_load(pair, key):
    m = json.loads(json.dumps(pair.manifest))
    m.pop(key)
    pair.write(m)
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: pair.load())


def test_artifact_file_absent_is_model_missing(pair):
    os.remove(pair.artifact_file())
    _expect(Reason.MODEL_MISSING, lambda: pair.load())


def test_checksum_mismatch_refuses_before_deserializing(pair):
    pair.mutate(sha256="0" * 64)
    err = _expect(Reason.MODEL_CHECKSUM_MISMATCH, lambda: pair.load())
    assert err.details["expected"] == "0" * 64


def test_tampered_artifact_is_caught(pair):
    path = pair.artifact_file()
    with open(path, "rb") as fh:
        raw = bytearray(fh.read())
    raw[-1] ^= 0xFF
    with open(path, "wb") as fh:
        fh.write(raw)
    assert sha256_of_file(path) != pair.manifest["sha256"]
    _expect(Reason.MODEL_CHECKSUM_MISMATCH, lambda: pair.load())


def test_model_version_pin_mismatch(pair):
    _expect(
        Reason.MODEL_VERSION_MISMATCH,
        lambda: pair.load(expected_model_version="другая-версия"),
    )


def test_model_version_pin_match_loads(pair):
    model = pair.load(expected_model_version=pair.manifest["model_version"])
    assert model.model_version == pair.manifest["model_version"]


def test_feature_schema_version_pin_mismatch(pair):
    _expect(
        Reason.MODEL_SCHEMA_INCOMPATIBLE,
        lambda: pair.load(expected_schema_version="другая-схема"),
    )


def test_timeframe_other_than_1m_refused(pair):
    _expect(
        Reason.MODEL_SCHEMA_INCOMPATIBLE,
        lambda: pair.mutate(timeframe="5m").load(),
    )


def test_lookback_steps_mismatch(pair):
    _expect(
        Reason.MODEL_SCHEMA_INCOMPATIBLE,
        lambda: pair.mutate(lookbackSteps=32).load(),
    )


def test_input_columns_order_mismatch(pair):
    swapped = list(reversed(FEATURE_COLUMNS))
    _expect(
        Reason.MODEL_SCHEMA_INCOMPATIBLE,
        lambda: pair.mutate(input_columns=swapped).load(),
    )


def test_classes_mapping_mismatch(pair):
    _expect(
        Reason.MODEL_SCHEMA_INCOMPATIBLE,
        lambda: pair.mutate(classes={"SELL_HOLD": 1, "NEUTRAL": 0, "BUY_HOLD": -1}).load(),
    )


def test_classes_must_be_object(pair):
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: pair.mutate(classes=["-1", "0", "1"]).load())


def test_unknown_format_unsupported(pair):
    _expect(
        Reason.MODEL_FORMAT_UNSUPPORTED,
        lambda: pair.mutate(format="onnx").load(),
    )


def test_corrupt_artifact_bytes_are_load_failed(pair):
    with open(pair.artifact_file(), "wb") as fh:
        fh.write(b"not an npz archive")
    pair.mutate(sha256=None)
    _expect(Reason.MODEL_LOAD_FAILED, lambda: pair.load())


def _rewrite_npz(path, **overrides):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays.update(overrides)
    np.savez(path, **arrays)


def test_artifact_classes_order_mismatch(pair):
    _rewrite_npz(pair.artifact_file(), classes=np.array([0, -1, 1]))
    pair.mutate(sha256=sha256_of_file(pair.artifact_file()))
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: pair.load())


def test_coef_shape_mismatch_in_artifact(pair):
    _rewrite_npz(pair.artifact_file(), coef=np.zeros((2, 5)))
    pair.mutate(sha256=sha256_of_file(pair.artifact_file()))
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: pair.load())


def test_coef_columns_vs_feature_names_mismatch(pair):
    _rewrite_npz(pair.artifact_file(), feature_names=np.array(["одна"]))
    pair.mutate(sha256=sha256_of_file(pair.artifact_file()))
    _expect(Reason.MODEL_SCHEMA_INCOMPATIBLE, lambda: pair.load())


class _WrongBuilder:
    schema_version = "wrong"
    feature_names = ("a",)
    is_placeholder = True

    def transform(self, window):
        return np.asarray([1.0])


def test_warmup_failure_is_model_predict_failed(pair):
    model = pair.load()
    window = np.zeros((64, 6), dtype=np.float64)
    err = _expect(
        Reason.MODEL_PREDICT_FAILED,
        lambda: warmup_check(model, _WrongBuilder(), window),
    )
    assert err.details.get("error_type")
    assert "error" not in err.details


def test_warmup_passes_with_matching_builder(pair):
    from src.service.feature_builder import PlaceholderFeatureBuilder
    model = pair.load()
    window = np.zeros((64, 6), dtype=np.float64)
    warmup_check(model, PlaceholderFeatureBuilder(), window)


def test_loader_does_not_fall_back_to_stub_on_refusal(pair):
    pair.mutate(format="onnx")
    try:
        pair.load()
    except ModelLoadError:
        pass
    else:
        pytest.fail("отказ должен бросать ModelLoadError, а не возвращать модель")
    assert not hasattr(model_loader, "_STUB_FALLBACK")
