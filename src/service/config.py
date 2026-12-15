
from __future__ import annotations

import os
from dataclasses import dataclass

from src.service.schemas import FEATURE_COLUMNS, LOOKBACK_STEPS, SCHEMA_VERSION, TIMEFRAME

MODE_STUB = "stub"
MODE_REAL = "real"

_DEFAULT_MODE = MODE_REAL


class ConfigError(RuntimeError):
    pass


def _get_str(name: str, default: str | None = None, *, required: bool = False) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        if required:
            raise ConfigError(
                f"Обязательная переменная окружения {name} не задана. "
                f"Смотри configs/service.env.example."
            )
        return default
    return value.strip()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} должна быть целым числом, получено {raw!r}") from exc


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    mapping = {"1": True, "true": True, "yes": True, "on": True,
               "0": False, "false": False, "no": False, "off": False}
    key = raw.strip().lower()
    if key not in mapping:
        raise ConfigError(f"{name} должна быть true/false, получено {raw!r}")
    return mapping[key]


@dataclass(frozen=True)
class Settings:

    host: str
    port: int
    log_level: str
    log_format: str

    predictor_mode: str
    artifact_dir: str
    model_manifest: str
    schema_version: str

    symbols_source: str
    allowed_symbols: tuple[str, ...] | None

    max_window_age_ms: int
    clock_skew_ms: int
    rd_lag_ms: int
    require_closed_confirmation: bool
    trust_source_ready: bool
    require_explicit_timestamps: bool
    latency_budget_ms: int

    state_dir: str

    @property
    def is_stub(self) -> bool:
        return self.predictor_mode == MODE_STUB


def load_settings(env_prefix: str = "") -> Settings:
    def env_name(name: str) -> str:
        return f"{env_prefix}{name}" if env_prefix else name

    mode = (_get_str(env_name("PREDICTOR_MODE"), _DEFAULT_MODE) or "").lower()
    if mode not in (MODE_STUB, MODE_REAL):
        raise ConfigError(
            f"PREDICTOR_MODE должен быть 'stub' или 'real', получено {mode!r}"
        )

    allowed_raw = _get_str(env_name("ALLOWED_SYMBOLS"))
    allowed_symbols: tuple[str, ...] | None = None
    if allowed_raw:
        allowed_symbols = tuple(s.strip() for s in allowed_raw.split(",") if s.strip())
        if not allowed_symbols:
            raise ConfigError("ALLOWED_SYMBOLS задан, но не содержит ни одного символа")

    settings = Settings(
        host=_get_str(env_name("HOST"), "127.0.0.1"),
        port=_get_int(env_name("PORT"), 8080),
        log_level=(_get_str(env_name("LOG_LEVEL"), "INFO") or "INFO").upper(),
        log_format=(_get_str(env_name("LOG_FORMAT"), "json") or "json").lower(),
        predictor_mode=mode,
        artifact_dir=_get_str(env_name("ARTIFACT_DIR"), "artifacts"),
        model_manifest=_get_str(env_name("MODEL_MANIFEST"), "manifests/model-manifest.json"),
        schema_version=_get_str(env_name("SCHEMA_VERSION"), SCHEMA_VERSION),
        symbols_source=_get_str(env_name("SYMBOLS_SOURCE"), "manifests/dataset-manifest.json"),
        allowed_symbols=allowed_symbols,
        max_window_age_ms=_get_int(env_name("MAX_WINDOW_AGE_MS"), 900_000),
        clock_skew_ms=_get_int(env_name("CLOCK_SKEW_MS"), 5_000),
        rd_lag_ms=_get_int(env_name("RD_LAG_MS"), 0),
        require_closed_confirmation=_get_bool(env_name("REQUIRE_CLOSED_CONFIRMATION"), False),
        trust_source_ready=_get_bool(env_name("TRUST_SOURCE_READY"), True),
        require_explicit_timestamps=_get_bool(env_name("REQUIRE_EXPLICIT_TIMESTAMPS"), False),
        latency_budget_ms=_get_int(env_name("LATENCY_BUDGET_MS"), 250),
        state_dir=_get_str(env_name("STATE_DIR"), ".state"),
    )

    if settings.port <= 0 or settings.port > 65535:
        raise ConfigError(f"PORT вне диапазона: {settings.port}")
    if settings.max_window_age_ms <= 0:
        raise ConfigError("MAX_WINDOW_AGE_MS должен быть положительным")
    if settings.clock_skew_ms < 0:
        raise ConfigError("CLOCK_SKEW_MS не может быть отрицательным")
    if settings.rd_lag_ms < 0:
        raise ConfigError("RD_LAG_MS не может быть отрицательным")
    if settings.schema_version != SCHEMA_VERSION:
        raise ConfigError(
            f"SCHEMA_VERSION={settings.schema_version!r} не совпадает с собранной "
            f"схемой {SCHEMA_VERSION!r}. Обновите код сервиса под новую схему."
        )

    return settings


EXPECTED_TIMEFRAME = TIMEFRAME
EXPECTED_LOOKBACK = LOOKBACK_STEPS
EXPECTED_FEATURE_COLUMNS = FEATURE_COLUMNS
