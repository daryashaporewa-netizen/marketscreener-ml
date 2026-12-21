
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.service import contract_ds
from src.service import schemas
from src.service.config import MODE_REAL, MODE_STUB, Settings, load_settings
from src.service.feature_builder import get_feature_builder
from src.service.logging_setup import configure_logging, log_event
from src.service.model_loader import ModelLoadError, load_artifact, warmup_check
from src.service.predictor_real import RealDirectionPredictor
from src.service.predictor_stub import STUB_MODEL_VERSION, StubDirectionPredictor
from src.service.schemas import (
    NON_READY_STATUSES,
    Reason,
    WindowEnvelope,
    WindowStatus,
    ItemResult,
    failure_result,
    make_idempotency_key,
)
from src.service.validation import (
    ValidationContext,
    WindowRejected,
    check_envelope_freshness,
    load_allowed_symbols,
    validate_envelope,
    validate_window,
)

logger = __import__("logging").getLogger("service")


@dataclass
class AppState:
    settings: Settings
    predictor: Any | None
    ready: bool
    readiness_reason: str | None
    readiness_details: dict[str, Any]
    now_fn: Callable[[], int]


def _sample_warmup_window() -> np.ndarray:
    base = np.linspace(100.0, 101.0, schemas.LOOKBACK_STEPS)
    window = np.zeros((schemas.LOOKBACK_STEPS, 6), dtype=np.float64)
    window[:, schemas.IDX_RD] = np.arange(schemas.LOOKBACK_STEPS, dtype=np.float64)
    window[:, schemas.IDX_OPEN] = base
    window[:, schemas.IDX_HIGH] = base + 0.1
    window[:, schemas.IDX_LOW] = base - 0.1
    window[:, schemas.IDX_CLOSE] = base + 0.05
    window[:, schemas.IDX_VOLUME] = 1000.0
    return window


def build_predictor(settings: Settings) -> tuple[Any | None, bool, str | None, dict[str, Any]]:
    if settings.predictor_mode == MODE_STUB:
        return StubDirectionPredictor(settings.schema_version), True, None, {}

    builder = get_feature_builder()

    expected_fs = builder.schema_version if not builder.is_placeholder else None

    try:
        model = load_artifact(
            settings.model_manifest,
            settings.artifact_dir,
            expected_model_version=_env_or_none("MODEL_VERSION"),
            expected_schema_version=expected_fs,
        )
    except ModelLoadError as exc:
        return None, False, exc.reason, exc.details

    if not builder.is_placeholder and builder.feature_names and model.feature_names:
        if tuple(builder.feature_names) != tuple(model.feature_names):
            return None, False, Reason.MODEL_SCHEMA_INCOMPATIBLE, {
                "why": "имена/порядок признаков билдера не совпали с моделью",
                "builder": list(builder.feature_names),
                "model": list(model.feature_names),
            }

    try:
        warmup_check(model, builder, _sample_warmup_window())
    except ModelLoadError as exc:
        return None, False, exc.reason, exc.details

    return RealDirectionPredictor(model, builder, settings.schema_version), True, None, {}


def _env_or_none(name: str) -> str | None:
    import os
    v = os.getenv(name)
    return v.strip() if v and v.strip() else None


def create_app(settings: Settings | None = None, *, now_fn: Callable[[], int] | None = None) -> FastAPI:
    if settings is None:
        settings = load_settings()
    configure_logging(settings.log_level, settings.log_format)

    predictor, ready, reason, details = build_predictor(settings)
    state = AppState(
        settings=settings,
        predictor=predictor,
        ready=ready,
        readiness_reason=reason,
        readiness_details=details,
        now_fn=now_fn or (lambda: int(time.time() * 1000)),
    )

    app = FastAPI(title="MarketScreener direction-state 1m", version=settings.schema_version)
    app.state.api = state

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log_event(logger, 50, "unhandled error", error=type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={
                "schema_version": settings.schema_version,
                "timeframe": schemas.TIMEFRAME,
                "generatedAt": state.now_fn(),
                "results": [failure_result(WindowStatus.MODEL_ERROR, Reason.INTERNAL_ERROR).model_dump()],
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "schema_version": settings.schema_version,
                "error": "MALFORMED_BODY",
                "detail": _safe_errors(exc),
                "results": [],
            },
        )

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "time": state.now_fn()}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        body: dict[str, Any] = {"ready": state.ready, "mode": state.settings.predictor_mode}
        if not state.ready:
            body["reason"] = state.readiness_reason
            body["details"] = state.readiness_details
        return JSONResponse(status_code=200 if state.ready else 503, content=body)

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        info: dict[str, Any] = {
            "schema_version": settings.schema_version,
            "timeframe": schemas.TIMEFRAME,
            "lookbackSteps": schemas.LOOKBACK_STEPS,
            "featureColumns": list(schemas.FEATURE_COLUMNS),
            "mode": settings.predictor_mode,
            "model_version": getattr(state.predictor, "model_version", None),
            "feature_schema_version": getattr(state.predictor, "feature_schema_version", None),
            "is_placeholder_builder": getattr(state.predictor, "is_placeholder", None),
            "ready": state.ready,
        }
        return info

    @app.post("/infer/direction")
    def infer_direction(envelope: WindowEnvelope) -> JSONResponse:
        started = time.perf_counter()
        ctx = ValidationContext.from_settings(settings, now_ms=state.now_fn())
        results: list[ItemResult] = []

        if not envelope.items:
            results.append(
                failure_result(WindowStatus.SCHEMA_ERROR, Reason.ITEMS_EMPTY,
                               generated_at=state.now_fn())
            )
            return _respond(results, settings, state, started)

        outcome = validate_envelope(envelope, ctx)

        if outcome.envelope_rejected is not None:
            exc = outcome.envelope_rejected
            for idx, item in enumerate(envelope.items):
                results.append(_failure_from(exc, item, state, idx))
            return _respond(results, settings, state, started)

        for idx, exc in outcome.rejected:
            results.append(_failure_from(exc, envelope.items[idx], state, idx))

        for idx, win in outcome.validated:
            results.append(_predict_for(win, state, settings, idx))

        results.sort(key=_result_order)
        return _respond(results, settings, state, started)

    @app.post("/ds/infer")
    async def infer_from_ds(request: Request) -> JSONResponse:
        started = time.perf_counter()
        body = await request.body()
        return _handle_ds_bytes(body, state, settings, started)

    return app


def _result_order(r: ItemResult) -> int:
    pid = r.processing_id or ""
    try:
        return int(pid.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return 0


def _safe_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    out = []
    for err in exc.errors():
        out.append({"loc": [str(x) for x in err.get("loc", [])], "type": err.get("type")})
    return out


def _make_processing_id(idx: int) -> str:
    return f"proc-{uuid.uuid4().hex[:12]}-{idx}"


def _failure_from(exc: WindowRejected, item: Any, state: AppState, idx: int) -> ItemResult:
    model_version = getattr(state.predictor, "model_version", None) if state.predictor else None
    return failure_result(
        exc.status,
        exc.reason,
        symbol=getattr(item, "symbol", None),
        window_start_ms=getattr(item, "windowStartTimestamp", None),
        window_end_ms=getattr(item, "windowEndTimestamp", None),
        num_points=getattr(item, "numPoints", None),
        details=exc.details,
        model_version=model_version,
        generated_at=state.now_fn(),
        processing_id=_make_processing_id(idx),
    )


def _predict_for(win: Any, state: AppState, settings: Settings, idx: int) -> ItemResult:
    processing_id = _make_processing_id(idx)
    generated_at = state.now_fn()

    if state.predictor is None or not state.ready:
        return failure_result(
            WindowStatus.MODEL_ERROR,
            state.readiness_reason or Reason.MODEL_MISSING,
            symbol=win.symbol, window_start_ms=win.window_start_ms,
            window_end_ms=win.window_end_ms, num_points=win.num_points,
            details=state.readiness_details, generated_at=generated_at,
            processing_id=processing_id,
        )

    try:
        pred = state.predictor.predict(win.array, window_end_ms=win.window_end_ms)
        pred.check_self_consistent()
    except Exception as exc:
        log_event(logger, 40, "predict failed", error=type(exc).__name__,
                  symbol=win.symbol, processing_id=processing_id)
        return failure_result(
            WindowStatus.MODEL_ERROR, Reason.MODEL_PREDICT_FAILED,
            symbol=win.symbol, window_start_ms=win.window_start_ms,
            window_end_ms=win.window_end_ms, num_points=win.num_points,
            model_version=getattr(state.predictor, "model_version", None),
            details={"error_type": type(exc).__name__}, generated_at=generated_at,
            processing_id=processing_id,
        )

    model_version = getattr(state.predictor, "model_version", STUB_MODEL_VERSION)
    key = make_idempotency_key(win.symbol, schemas.TIMEFRAME, win.window_end_ms, model_version)

    result = ItemResult(
        symbol=win.symbol,
        windowStartTimestamp=win.window_start_ms,
        windowEndTimestamp=win.window_end_ms,
        numPoints=win.num_points,
        status=WindowStatus.READY,
        reason=pred.reason,
        state=pred.state,
        confidence=pred.confidence,
        probabilities=pred.probabilities,
        schema_version=settings.schema_version,
        feature_schema_version=getattr(state.predictor, "feature_schema_version", None),
        model_version=model_version,
        label_definition_version=getattr(state.predictor, "label_definition_version", None),
        dataset_manifest_hash=getattr(state.predictor, "dataset_manifest_hash", None),
        processing_id=processing_id,
        idempotency_key=key,
        generatedAt=generated_at,
    )
    return result


def _handle_ds_bytes(body: bytes, state: AppState, settings: Settings, started: float) -> JSONResponse:
    import json as _json

    results: list[ItemResult] = []
    try:
        raw = _json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return JSONResponse(
            status_code=422,
            content={
                "schema_version": settings.schema_version,
                "error": "MALFORMED_BODY",
                "detail": {"why": "тело не разбирается как JSON"},
                "results": [],
            },
        )

    ext = contract_ds.parse(raw)
    if ext is None:
        return JSONResponse(
            status_code=422,
            content={
                "schema_version": settings.schema_version,
                "error": "MALFORMED_BODY",
                "detail": {"why": "тело не соответствует внешнему DS-контракту"},
                "results": [],
            },
        )

    tr = contract_ds.translate(ext, trust_source_ready=settings.trust_source_ready)
    if not tr.envelope_ok:
        for t in tr.items or [TranslatedPlaceholder(idx=i) for i in range(len(ext.items))]:
            results.append(failure_result(
                tr.envelope_status, tr.envelope_reason,
                symbol=getattr(t, "symbol", None),
                details=tr.envelope_details,
                generated_at=state.now_fn(),
                processing_id=_make_processing_id(getattr(t, "index", 0)),
            ))
        if not results:
            results.append(failure_result(
                tr.envelope_status, tr.envelope_reason,
                details=tr.envelope_details, generated_at=state.now_fn(),
                processing_id=_make_processing_id(0),
            ))
        return _respond(results, settings, state, started)

    ctx = ValidationContext.from_settings(settings, now_ms=state.now_fn())

    if ext.generatedAt is not None:
        try:
            check_envelope_freshness(ext.generatedAt, ctx)
        except WindowRejected as exc:
            for t in tr.items:
                results.append(failure_result(
                    exc.status, exc.reason, symbol=getattr(t, "symbol", None),
                    details=exc.details, generated_at=state.now_fn(),
                    processing_id=_make_processing_id(getattr(t, "index", 0)),
                ))
            return _respond(results, settings, state, started)

    for t in tr.items:
        if t.source_status is not None and t.item is None:
            results.append(failure_result(
                t.source_status, t.source_reason, symbol=t.symbol,
                details=t.details, generated_at=state.now_fn(),
                processing_id=_make_processing_id(t.index),
            ))
            continue

        try:
            win = validate_window(t.item, ctx)
        except WindowRejected as exc:
            results.append(_failure_from(exc, t.item, state, t.index))
            continue

        results.append(_predict_for(win, state, settings, t.index))

    results.sort(key=_result_order)
    return _respond(results, settings, state, started)


class TranslatedPlaceholder:

    def __init__(self, idx: int) -> None:
        self.index = idx
        self.symbol = None


def _respond(results: list[ItemResult], settings: Settings, state: AppState, started: float) -> JSONResponse:
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    for r in results:
        log_event(
            logger, 20, "inference result",
            processing_id=r.processing_id, symbol=r.symbol, timeframe=r.timeframe,
            window_end=r.windowEndTimestamp, status=r.status.value, reason=r.reason,
            model_version=r.model_version, schema_version=r.schema_version,
            latency_ms=latency_ms, mode=settings.predictor_mode,
        )

    if latency_ms > settings.latency_budget_ms:
        log_event(logger, 30, "latency budget exceeded",
                  latency_ms=latency_ms, budget_ms=settings.latency_budget_ms)

    body = {
        "schema_version": settings.schema_version,
        "timeframe": schemas.TIMEFRAME,
        "generatedAt": state.now_fn(),
        "results": [schemas.json_safe(r.model_dump()) for r in results],
    }
    return JSONResponse(status_code=200, content=body)


def _require_allowlist(settings: Settings) -> None:
    """Отказ при старте сервера, если allowlist не определён.

    Проверяется в main(), а не в create_app: module-level app создаётся при
    импорте с дефолтными настройками, и жёсткий отказ в create_app сломал бы
    сам импорт (в том числе conftest тестов). Здесь падает только реальный
    запуск сервера без ALLOWED_SYMBOLS.
    """
    try:
        load_allowed_symbols(settings)
    except ValueError as exc:
        raise RuntimeError(
            f"сервис не запускается: не определён список допустимых инструментов — {exc}"
        ) from exc


def main() -> None:
    import uvicorn

    _require_allowlist(settings)
    log_event(logger, 20, "starting service",
              mode=settings.predictor_mode, host=settings.host, port=settings.port,
              schema_version=settings.schema_version)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level.lower())


settings = load_settings()
app = create_app(settings)


if __name__ == "__main__":
    main()
