
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.service.schemas import (
    CLASS_NAMES,
    CLASS_TO_CODE,
    CODE_TO_CLASS,
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    Reason,
    TIMEFRAME,
)


class ModelLoadError(RuntimeError):

    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"{reason}: {details or {}}")
        self.reason = reason
        self.details = details or {}


@dataclass(frozen=True)
class LoadedModel:

    model_version: str
    feature_schema_version: str
    label_definition_version: str | None
    dataset_manifest_hash: str | None
    format: str
    estimator: Any
    feature_names: tuple[str, ...]
    classes: tuple[int, ...]
    library_version: str | None


def sha256_of_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_manifest(manifest_path: str) -> dict[str, Any]:

    if not os.path.exists(manifest_path):
        raise ModelLoadError(
            Reason.MODEL_MISSING,
            {"why": "model-manifest.json не найден", "path": manifest_path,
             "expected_from": "ML-пайплайн"},
        )
    with open(manifest_path, "r", encoding="utf-8") as fh:
        try:
            manifest = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ModelLoadError(
                Reason.MODEL_SCHEMA_INCOMPATIBLE,
                {"why": "model-manifest.json невалидный JSON"},
            ) from exc
    if not isinstance(manifest, dict):
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "корень model-manifest.json должен быть объектом"},
        )
    return manifest


def _require(manifest: dict[str, Any], key: str, reason: str = Reason.MODEL_SCHEMA_INCOMPATIBLE) -> Any:
    if key not in manifest or manifest[key] in (None, ""):
        raise ModelLoadError(reason, {"why": f"в манифесте нет обязательного поля {key!r}"})
    return manifest[key]


def load_artifact(
    manifest_path: str,
    artifact_dir: str,
    *,
    expected_model_version: str | None = None,
    expected_schema_version: str | None = None,
) -> LoadedModel:

    manifest = load_model_manifest(manifest_path)

    model_version = str(_require(manifest, "model_version"))
    artifact_file = str(_require(manifest, "artifact_file"))
    fmt = str(_require(manifest, "format")).lower()

    tf = manifest.get("timeframe", TIMEFRAME)
    if tf != TIMEFRAME:
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "модель не для 1m", "expected": TIMEFRAME, "got": tf},
        )
    lookback = manifest.get("lookbackSteps", LOOKBACK_STEPS)
    if lookback != LOOKBACK_STEPS:
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "модель с другим размером окна", "expected": LOOKBACK_STEPS, "got": lookback},
        )

    input_columns = tuple(manifest.get("input_columns", list(FEATURE_COLUMNS)))
    if input_columns != FEATURE_COLUMNS:
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "input_columns модели не совпадает с каноном сервиса",
             "expected": list(FEATURE_COLUMNS), "got": list(input_columns)},
        )

    classes_map = manifest.get("classes")
    if classes_map is not None:
        if not isinstance(classes_map, dict):
            raise ModelLoadError(
                Reason.MODEL_SCHEMA_INCOMPATIBLE,
                {"why": "classes должен быть объектом {имя: код}"},
            )
        normalized = {str(k): int(v) for k, v in classes_map.items()}
        if normalized != CLASS_TO_CODE:
            raise ModelLoadError(
                Reason.MODEL_SCHEMA_INCOMPATIBLE,
                {"why": "маппинг классов модели расходится с каноном",
                 "expected": CLASS_TO_CODE, "got": normalized},
            )
    class_codes = tuple(sorted(CLASS_TO_CODE.values()))

    feature_schema_version = str(_require(manifest, "feature_schema_version"))
    if expected_schema_version is not None and feature_schema_version != expected_schema_version:
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "feature_schema_version модели не совпал с ожиданием сервиса",
             "expected": expected_schema_version, "got": feature_schema_version},
        )

    if expected_model_version is not None and model_version != expected_model_version:
        raise ModelLoadError(
            Reason.MODEL_VERSION_MISMATCH,
            {"why": "версия модели не совпала с ожидаемой (MODEL_VERSION env)",
             "expected": expected_model_version, "got": model_version},
        )

    artifact_path = os.path.join(artifact_dir, artifact_file)
    if not os.path.exists(artifact_path):
        raise ModelLoadError(
            Reason.MODEL_MISSING,
            {"why": "файл артефакта не найден в ARTIFACT_DIR",
             "path": artifact_path, "expected_from": "ML-пайплайн (закрытый канал)"},
        )

    expected_sha = manifest.get("sha256")
    if expected_sha:
        actual_sha = sha256_of_file(artifact_path)
        if actual_sha.lower() != str(expected_sha).lower():
            raise ModelLoadError(
                Reason.MODEL_CHECKSUM_MISMATCH,
                {"why": "SHA-256 артефакта не совпал с манифестом — файл поврежден или подменен",
                 "expected": str(expected_sha), "got": actual_sha},
            )

    estimator, feature_names, lib_version = _load_by_format(fmt, artifact_path)

    if not hasattr(estimator, "predict_proba"):
        raise ModelLoadError(
            Reason.MODEL_FORMAT_UNSUPPORTED,
            {"why": "у загруженной модели нет predict_proba — "
                    "сервис не сможет вернуть confidence/probabilities",
             "type": type(estimator).__name__},
        )

    model_classes = getattr(estimator, "classes_", None)
    if model_classes is not None:
        got = tuple(int(c) for c in model_classes)
        if got != (-1, 0, 1):
            raise ModelLoadError(
                Reason.MODEL_SCHEMA_INCOMPATIBLE,
                {"why": "classes_ модели не в каноническом порядке (-1,0,1) — "
                         "вероятности перепутались бы местами",
                 "expected": [-1, 0, 1], "got": list(got)},
            )

    return LoadedModel(
        model_version=model_version,
        feature_schema_version=feature_schema_version,
        label_definition_version=manifest.get("label_definition_version"),
        dataset_manifest_hash=manifest.get("dataset_manifest_hash"),
        format=fmt,
        estimator=estimator,
        feature_names=tuple(feature_names),
        classes=class_codes,
        library_version=lib_version,
    )


def _load_by_format(fmt: str, path: str) -> tuple[Any, list[str], str | None]:
    try:
        if fmt == "npz_linear":
            return _load_npz_linear(path)
        if fmt == "joblib":
            return _load_joblib(path)
        if fmt == "sklearn_pickle":
            return _load_pickle(path)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            Reason.MODEL_LOAD_FAILED,
            {"why": "ошибка при загрузке артефакта", "format": fmt,
             "error_type": type(exc).__name__},
        ) from exc

    raise ModelLoadError(
        Reason.MODEL_FORMAT_UNSUPPORTED,
        {"why": "неизвестный формат артефакта", "format": fmt,
         "supported": ["npz_linear", "joblib", "sklearn_pickle"]},
    )


def _load_npz_linear(path: str) -> tuple[Any, list[str], str | None]:
    with np.load(path, allow_pickle=False) as data:
        coef = data["coef"]
        intercept = data["intercept"]
        feature_names = [str(x) for x in data["feature_names"]]
        classes = [int(x) for x in data["classes"]]
        lib_version = str(data["library_version"]) if "library_version" in data else None

    if tuple(classes) != (-1, 0, 1):
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "classes в артефакте не (-1,0,1)", "got": classes},
        )
    if coef.ndim != 2 or coef.shape[0] != 3:
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "coef должен иметь форму (3, n_features)", "shape": list(coef.shape)},
        )
    if coef.shape[1] != len(feature_names):
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "число колонок coef не совпало с числом имен признаков",
             "coef_cols": int(coef.shape[1]), "names": len(feature_names)},
        )

    class _LinearSoftmax:

        def __init__(self, w: np.ndarray, b: np.ndarray, names: list[str]) -> None:
            self._w = w
            self._b = b
            self.feature_names = names

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            x2d = np.atleast_2d(np.asarray(x, dtype=np.float64))
            if x2d.shape[1] != self._w.shape[1]:
                raise ValueError(
                    f"признаков {x2d.shape[1]}, модель ожидает {self._w.shape[1]}"
                )
            logits = x2d @ self._w.T + self._b
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            return exp / exp.sum(axis=1, keepdims=True)

    return _LinearSoftmax(coef, intercept, feature_names), feature_names, lib_version


def _load_joblib(path: str) -> tuple[Any, list[str], str | None]:
    import joblib

    try:
        estimator = joblib.load(path)
    except AttributeError as exc:
        if "XGBAdapter" not in str(exc):
            raise
        estimator = _load_joblib_with_adapter_shim(joblib, path)

    names = list(getattr(estimator, "feature_names_in_", []))
    if not names:
        raise ModelLoadError(
            Reason.MODEL_SCHEMA_INCOMPATIBLE,
            {"why": "у загруженной модели нет feature_names_in_ — "
                    "нельзя сверить порядок признаков с билдером"},
        )
    version = None
    try:
        import sklearn
        version = sklearn.__version__
    except Exception:
        pass
    return estimator, names, version


class _XGBAdapterShim:
    """Временная замена __main__.XGBAdapter из scripts/export_e9_joblib.py.

    Артефакт E9 сериализован через joblib-обёртку кастомного класса, который
    определён только в scripts/ роли ML (не в src/). pickle хранит его как
    '__main__.XGBAdapter', поэтому прямой joblib.load падает. Класс-заглушка
    обязан повторять методы оригинала; расхождение поймает warmup_check и
    сверка предсказаний в parity-тесте. Постоянное решение — перенести класс
    в src/, после чего эту заглушку удалить.
    """

    def __init__(self, model: Any, feature_names: Any) -> None:
        self._model = model
        self.feature_names_in_ = feature_names
        self.classes_ = np.array([-1, 0, 1])

    def predict_proba(self, X: Any) -> Any:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self._model.predict_proba(X)

    def predict(self, X: Any) -> Any:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


def _load_joblib_with_adapter_shim(joblib: Any, path: str) -> Any:
    import __main__

    marker = object()
    prev = getattr(__main__, "XGBAdapter", marker)
    __main__.XGBAdapter = _XGBAdapterShim
    try:
        return joblib.load(path)
    finally:
        if prev is marker:
            if hasattr(__main__, "XGBAdapter"):
                del __main__.XGBAdapter
        else:
            __main__.XGBAdapter = prev


def _load_pickle(path: str) -> tuple[Any, list[str], str | None]:
    import pickle

    with open(path, "rb") as fh:
        estimator = pickle.load(fh)
    names = list(getattr(estimator, "feature_names_in_", []))
    return estimator, names, None


def warmup_check(model: LoadedModel, builder: Any, sample_window: np.ndarray) -> None:
    try:
        feats = builder.transform(sample_window)
        proba = model.estimator.predict_proba(feats)
    except Exception as exc:
        raise ModelLoadError(
            Reason.MODEL_PREDICT_FAILED,
            {"why": "провалился прогрев модели", "error_type": type(exc).__name__},
        ) from exc

    arr = np.asarray(proba)
    if arr.ndim != 2 or arr.shape != (1, len(CLASS_NAMES)):
        raise ModelLoadError(
            Reason.MODEL_BAD_OUTPUT,
            {"why": "predict_proba вернул неожиданную форму", "shape": list(arr.shape)},
        )
    if abs(float(arr.sum()) - 1.0) > 1e-6:
        raise ModelLoadError(
            Reason.MODEL_BAD_OUTPUT,
            {"why": "сумма вероятностей не 1", "sum": float(arr.sum())},
        )
