
from __future__ import annotations

import argparse
import json
import sys
import time

import httpx
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from fixtures.generate import _full_window
from src.service.schemas import CLASS_NAMES, CODE_TO_CLASS, MINUTE_MS

FAILS: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"{'OK  ' if ok else 'FAIL'}  {label}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(label)


def fresh_envelope(symbol: str = "SYNTH-A", trend: str = "up") -> dict:
    now = int(time.time() * 1000)
    start = now - 64 * MINUTE_MS
    rng = np.random.default_rng(1)
    return _full_window(symbol, trend, rng, start_ts=start, generated_at=now)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8099")
    ap.add_argument("--symbol", default="SYNTH-A")
    args = ap.parse_args()

    with httpx.Client(base_url=args.base_url, trust_env=False, timeout=10.0) as c:
        h = c.get("/healthz").json()
        check("healthz жив", h.get("status") == "ok", json.dumps(h))

        rz = c.get("/readyz")
        check("readyz отвечает", rz.status_code in (200, 503),
              f"HTTP {rz.status_code}, ready={rz.json().get('ready')}")

        md = c.get("/metadata").json()
        check("metadata: таймфрейм 1m", md.get("timeframe") == "1m")
        check("metadata: окно 64", md.get("lookbackSteps") == 64)
        check("metadata: порядок колонок канон",
              md.get("featureColumns") == ["rd_value", "open", "high", "low", "close", "volume"],
              str(md.get("featureColumns")))
        check("metadata: режим виден", md.get("mode") in ("stub", "real"),
              f"mode={md.get('mode')} model={md.get('model_version')}")

        ready = rz.json().get("ready")

        env = fresh_envelope(args.symbol)
        r = c.post("/infer/direction", json=env).json()["results"][0]

        if ready:
            check("свежее окно принято (READY)", r["status"] == "READY",
                  f"status={r['status']} reason={r['reason']}")
            check("есть state", r["state"] in (-1, 0, 1), str(r["state"]))
            check("confidence в [0,1]", r["confidence"] is not None and 0.0 <= r["confidence"] <= 1.0,
                  str(r["confidence"]))
            probs = r["probabilities"] or {}
            check("probabilities: ровно 3 класса", set(probs) == set(CLASS_NAMES), str(sorted(probs)))
            check("probabilities: сумма = 1",
                  probs and abs(sum(probs.values()) - 1.0) < 1e-6,
                  str(sum(probs.values())) if probs else "нет")
            check("confidence = вероятность выбранного класса",
                  probs and abs(probs[CODE_TO_CLASS[r["state"]]] - r["confidence"]) < 1e-6)
            check("есть idempotency_key", bool(r.get("idempotency_key")),
                  str(r.get("idempotency_key")))
            check("есть processing_id", bool(r.get("processing_id")))
            check("numPoints = 64", r["numPoints"] == 64, str(r["numPoints"]))
            check("границы окна на месте",
                  r["windowStartTimestamp"] is not None and r["windowEndTimestamp"] is not None)
            check("версии в ответе", bool(r.get("schema_version")) and bool(r.get("model_version")))

            r2 = c.post("/infer/direction", json=env).json()["results"][0]
            check("идемпотентный ключ стабилен при повторе",
                  r["idempotency_key"] == r2["idempotency_key"])
            check("processing_id уникален на обработку",
                  r["processing_id"] != r2["processing_id"])
        else:
            check("не-готовый сервис даёт отказ без прогноза",
                  r["status"] == "MODEL_ERROR" and r["state"] is None,
                  f"status={r['status']} reason={r['reason']}")

        old = fresh_envelope(args.symbol)
        shift = 10_000_000
        for it in old["items"]:
            it["windowStartTimestamp"] -= shift
            it["windowEndTimestamp"] -= shift
            it["timestamps"] = [t - shift for t in it["timestamps"]]
        ro = c.post("/infer/direction", json=old).json()["results"][0]
        check("протухшее окно -> STALE без прогноза",
              ro["status"] == "STALE" and ro["state"] is None,
              f"status={ro['status']} reason={ro['reason']}")

        bad = c.post("/infer/direction", json={"timeframe": "1m"})
        check("битое тело -> 422", bad.status_code == 422,
              f"HTTP {bad.status_code}")
        check("422 не несёт прогнозов", bad.json().get("results") == [])

    print()
    if FAILS:
        print(f"СМОУК УПАЛ: {len(FAILS)} проверок -> {FAILS}")
        return 1
    print("СМОУК ЗЕЛЁНЫЙ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
