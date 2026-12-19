from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent

MINUTE_MS = 60_000
LOOKBACK = 64
COLS = ["rd_value", "open", "high", "low", "close", "volume"]
WS = 1_797_616_500_000
WE = WS + (LOOKBACK - 1) * MINUTE_MS


def rows(n: int = LOOKBACK) -> list[list[float]]:
    out = []
    for i in range(n):
        p = 100.0 + i * 0.1
        out.append([0.5 + i * 0.01, round(p, 4), round(p + 0.2, 4),
                    round(p - 0.2, 4), round(p + 0.1, 4), float(100 + i)])
    return out


def provenance(lag_ms: int = 19_800) -> list[dict]:
    return [{"observationMode": "observed", "rdVersion": "rd-minute-close-v1",
             "availableAt": WS + i * MINUTE_MS + MINUTE_MS + lag_ms}
            for i in range(LOOKBACK)]


def envelope(**over) -> dict:
    env = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": LOOKBACK,
        "featureColumns": list(COLS),
        "generatedAt": WE + MINUTE_MS + 1_000,
        "items": [{
            "symbol": "SYNTH-A",
            "state": "READY",
            "reason": None,
            "pointsCollected": LOOKBACK,
            "expectedPoints": LOOKBACK,
            "windowStartTimestamp": WS,
            "windowEndTimestamp": WE,
            "features": rows(),
        }],
    }
    env.update(over)
    return env


CASES: dict[str, dict] = {
    "valid_int_generated_at.json": envelope(),

    "iso_generated_at.json": envelope(
        generatedAt="2026-12-18T18:59:34.643Z"),

    "rd_provenance_lag.json": envelope(
        items=[{
            "symbol": "SYNTH-A", "state": "READY", "reason": None,
            "pointsCollected": LOOKBACK, "expectedPoints": LOOKBACK,
            "windowStartTimestamp": WS, "windowEndTimestamp": WE,
            "rdProvenance": provenance(19_800),
            "features": rows(),
        }, {
            "symbol": "SYNTH-B", "state": "READY", "reason": None,
            "pointsCollected": LOOKBACK, "expectedPoints": LOOKBACK,
            "windowStartTimestamp": WS, "windowEndTimestamp": WE,
            "rdProvenance": provenance(42_129),
            "features": rows(),
        }]),

    "missing_state.json": envelope(
        items=[{k: v for k, v in envelope()["items"][0].items() if k != "state"}]),

    "unknown_state.json": envelope(
        items=[{**envelope()["items"][0], "state": "OK"}]),

    "missing_points.json": envelope(
        items=[{k: v for k, v in envelope()["items"][0].items()
                if k not in ("pointsCollected", "expectedPoints")}]),

    "stale_envelope.json": envelope(
        generatedAt=WE + MINUTE_MS - 900_001),
}

DESCRIPTION = {
    "valid_int_generated_at.json":
        "эталон: int generatedAt, state=READY, 64x6 — проходит весь контракт",
    "iso_generated_at.json":
        "воспроизводит BLOCKER реального API: generatedAt ISO-8601 строкой",
    "rd_provenance_lag.json":
        "расчёт лага RD: SYNTH-A лаг 19.8 с, SYNTH-B лаг 42.1 с (разные, "
        "чтобы показать, что скрипт действительно считает, а не печатает константу)",
    "missing_state.json":
        "отсутствующий state: адаптер выставит lastBarClosed=True независимо от "
        "trust_source_ready — допущение должно быть видно в диагностике",
    "unknown_state.json":
        "неизвестное значение state ('OK') -> SCHEMA_ERROR/SCHEMA_BAD_DTYPE",
    "missing_points.json":
        "READY без pointsCollected/expectedPoints -> SCHEMA_POINT_COUNT_MISMATCH",
    "stale_envelope.json":
        "generatedAt старше 900 000 мс -> STALE/STALE_ENVELOPE_GENERATED_AT",
}


def main() -> None:
    manifest: dict[str, str] = {}
    for name, env in CASES.items():
        text = json.dumps(env, ensure_ascii=False, separators=(",", ":"))
        (OUT / name).write_text(text, encoding="utf-8")
        manifest[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()

    (OUT / "cases-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    for name in CASES:
        print(f"{manifest[name][:16]}  {name}")
    print(f"\nсгенерировано: {len(CASES)} кейсов + cases-manifest.json")
    print("воспроизведение: python fixtures/ds_check/generate_cases.py")


if __name__ == "__main__":
    main()
