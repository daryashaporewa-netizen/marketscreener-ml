from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.service import contract_ds
from src.service.contract_ds import EXTERNAL_CONTRACT_VERSION, ExternalEnvelope
from src.service.schemas import (
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    MINUTE_MS,
    SCHEMA_VERSION,
    TIMEFRAME,
    WindowEnvelope,
    WindowItem,
)
from src.service.validation import (
    ValidationContext,
    WindowRejected,
    validate_envelope,
)

BLOCKER = "BLOCKER"
MISMATCH = "MISMATCH"
NOTE = "NOTE"

# Пункт 2 ревью: проверка идёт в reference/default mode, а не в настройках
# работающего сервиса. Значения совпадают с дефолтами config.py на момент
# правки; баннер печатает их явно, чтобы вывод нельзя было принять за прод-конфиг.
REFERENCE_VALIDATION = {
    "max_window_age_ms": 900_000,
    "clock_skew_ms": 0,
    "rd_lag_ms": 0,
    "require_closed_confirmation": False,
    "require_explicit_timestamps": False,
    "trust_source_ready": False,
}

findings: list[tuple[str, str, str]] = []


def add(level: str, what: str, detail: str) -> None:
    findings.append((level, what, detail))


def val(x: Any) -> str:
    s = repr(x)
    return s if len(s) <= 120 else s[:117] + "..."


def shape_of(raw: Any) -> str:
    if isinstance(raw, dict):
        return f"объект с ключами {sorted(raw.keys())}"
    if isinstance(raw, list):
        return f"список из {len(raw)} элементов"
    return f"{type(raw).__name__}: {val(raw)}"


def check_top_level(raw: Any) -> None:
    if not isinstance(raw, dict):
        add(BLOCKER, "форма ответа",
            f"ожидали объект-конверт, получили {shape_of(raw)}. "
            "Адаптер умеет только конверт с ключом items[].")
        return
    if "items" not in raw:
        add(BLOCKER, "форма ответа",
            f"нет ключа items; есть {sorted(raw.keys())}. "
            "Возможные причины: голый список окон, пагинация (data/results/next), "
            "ошибка API в JSON.")
    elif not isinstance(raw["items"], list):
        add(BLOCKER, "форма ответа", f"items не список: {shape_of(raw['items'])}")
    else:
        keys = sorted({k for it in raw["items"] if isinstance(it, dict) for k in it})
        add(NOTE, "поля items[]", f"обнаруженные ключи: {keys}")
        known = {
            "symbol", "state", "reason", "pointsCollected", "expectedPoints",
            "windowStartTimestamp", "windowEndTimestamp", "features",
        }
        extra = [k for k in keys if k not in known]
        if extra:
            add(NOTE, "неизвестные поля items[]",
                f"{extra} — вне нашего контракта, адаптер игнорирует (extra=ignore), "
                "это не ошибка. Поле rdProvenance разбирается отдельно ниже "
                "(расчёт лага RD); остальные поля семантику не несут")


def check_envelope_fields(raw: dict) -> None:
    cv = raw.get("contractVersion")
    if cv is None:
        add(BLOCKER, "contractVersion",
            "отсутствует в теле ответа. Адаптер требует его равным "
            f"{EXTERNAL_CONTRACT_VERSION!r}; отсутствие даёт SCHEMA_ERROR. "
            "Параметр в URL на это не влияет — сверяется поле тела.")
    elif cv != EXTERNAL_CONTRACT_VERSION:
        add(BLOCKER, "contractVersion",
            f"получили {val(cv)}, ожидаем {EXTERNAL_CONTRACT_VERSION!r}")

    tf = raw.get("timeframe")
    if tf is not None and tf != TIMEFRAME:
        add(MISMATCH, "timeframe", f"получили {val(tf)}, ожидаем {TIMEFRAME!r}")
    elif tf is None:
        add(NOTE, "timeframe", "отсутствует — адаптер это допускает")

    lb = raw.get("lookbackSteps")
    if lb is not None and lb != LOOKBACK_STEPS:
        add(MISMATCH, "lookbackSteps", f"получили {val(lb)}, ожидаем {LOOKBACK_STEPS}")
    elif lb is None:
        add(NOTE, "lookbackSteps", "отсутствует — адаптер это допускает")

    fc = raw.get("featureColumns")
    if fc is not None and list(fc) != list(FEATURE_COLUMNS):
        add(MISMATCH, "featureColumns",
            f"порядок/состав не совпадает: получили {val(list(fc))}, "
            f"ожидаем {list(FEATURE_COLUMNS)}. Сверка строгая по порядку.")
    elif fc is None:
        add(NOTE, "featureColumns",
            "отсутствует — адаптер не сверяет порядок, но валидатор будет "
            "интерпретировать колонки по позиционному порядку FEATURE_COLUMNS")

    ga = raw.get("generatedAt")
    if ga is None:
        add(NOTE, "generatedAt",
            "отсутствует — проверка возраста конверта пропускается "
            "(необязательное поле не отвергает окно)")
    elif isinstance(ga, str):
        add(BLOCKER, "generatedAt",
            f"пришло строкой {val(ga)} (ISO-8601), контракт требует int миллисекунд "
            "от начала эпохи. Pydantic не приводит ISO-дату к int: ExternalEnvelope "
            "не валидируется, parse() возвращает None, /ds/infer отвечает 422 "
            "MALFORMED_BODY без указания причины. Блокирует ВСЕ окна, а не одно.")
    elif not isinstance(ga, int):
        add(BLOCKER, "generatedAt", f"не int: {val(ga)} ({type(ga).__name__})")
    else:
        add(NOTE, "generatedAt", f"присутствует: {ga}")


def check_item(i: int, it: Any) -> None:
    if not isinstance(it, dict):
        add(BLOCKER, f"items[{i}]", f"не объект: {shape_of(it)}")
        return
    tag = f"items[{i}]"
    sym = it.get("symbol")
    label = f"{tag} ({sym})" if sym else tag

    for f in ("windowStartTimestamp", "windowEndTimestamp", "pointsCollected",
              "expectedPoints"):
        v = it.get(f)
        if v is not None and isinstance(v, str):
            add(MISMATCH, f"{label}.{f}",
                f"строка {val(v)} вместо числа. Pydantic приведёт её к int "
                "молча, но это расхождение типа в контракте.")

    st = it.get("state")
    if st is None:
        add(NOTE, f"{label}.state",
            "отсутствует — адаптер трактует как READY И выставит "
            "lastBarClosed=True/lastBarComplete=True НЕЗАВИСИМО от "
            "trust_source_ready (contract_ds.py: not state_str → closed=True). "
            "Это допущение о готовности данных, а не подтверждение закрытости")
    elif str(st).strip().upper() not in ("READY", "WARMUP"):
        add(BLOCKER, f"{label}.state",
            f"значение {val(st)} адаптер не знает: принимает только READY/WARMUP, "
            "остальное даёт SCHEMA_ERROR/SCHEMA_BAD_DTYPE")

    rs = it.get("reason")
    if st is not None and str(st).strip().upper() == "WARMUP":
        known = set(contract_ds._SOURCE_REASON_MAP)
        if rs not in known:
            add(MISMATCH, f"{label}.reason",
                f"неизвестная причина источника {val(rs)} (знаем {sorted(known)}); "
                "адаптер свалит её в WARMUP/WARMUP_INSUFFICIENT_HISTORY")

    pc, ex = it.get("pointsCollected"), it.get("expectedPoints")
    if (st is None or str(st).strip().upper() == "READY"):
        if pc is None or ex is None:
            add(BLOCKER, f"{label}.pointsCollected/expectedPoints",
                "отсутствуют при state=READY — адаптер даёт "
                "SCHEMA_ERROR/SCHEMA_POINT_COUNT_MISMATCH. Риск подтверждён: "
                "readyOnly=true может делать эти поля избыточными для источника")
        elif pc != ex:
            add(MISMATCH, f"{label}", f"pointsCollected={pc} != expectedPoints={ex}")

    ws, we = it.get("windowStartTimestamp"), it.get("windowEndTimestamp")
    if ws is None or we is None:
        add(BLOCKER, f"{label} timestamps",
            f"windowStart={val(ws)}, windowEnd={val(we)} — нужны оба")
    else:
        try:
            ws_i, we_i = int(ws), int(we)
            n = int(ex) if ex is not None else LOOKBACK_STEPS
            expected_end = ws_i + (n - 1) * MINUTE_MS
            if we_i != expected_end:
                add(MISMATCH, f"{label} границы окна",
                    f"windowEnd != windowStart + (n-1)*60000 "
                    f"(получили разрыв {we_i - ws_i} мс при n={n}). "
                    "По ответам заказчика окно = 64 последовательные минуты")
            if ws_i % MINUTE_MS:
                add(MISMATCH, f"{label} windowStart",
                    f"{ws_i} не кратен 60000 — метка не на границе минуты")
        except (TypeError, ValueError) as exc:
            add(BLOCKER, f"{label} timestamps", f"не приводятся к int: {exc}")

    feats = it.get("features")
    if feats is None:
        add(BLOCKER, f"{label}.features", "отсутствуют")
        return
    if not isinstance(feats, list):
        add(BLOCKER, f"{label}.features", f"не список: {shape_of(feats)}")
        return
    n_rows = len(feats)
    widths = {len(r) for r in feats if isinstance(r, (list, tuple))}
    bad_rows = [r for r in feats if not isinstance(r, (list, tuple))]
    if bad_rows:
        add(BLOCKER, f"{label}.features",
            f"{len(bad_rows)} строк не массивы (первая: {val(bad_rows[0])})")
    elif widths != {len(FEATURE_COLUMNS)}:
        add(BLOCKER, f"{label}.features",
            f"ширина стр {sorted(widths)} != {{{len(FEATURE_COLUMNS)}}}")
    if n_rows != LOOKBACK_STEPS:
        add(MISMATCH, f"{label}.features",
            f"{n_rows} строк != {LOOKBACK_STEPS} баров окна")

    nonfinite = 0
    for r in feats:
        if isinstance(r, (list, tuple)):
            for v in r:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    nonfinite += 1
                    continue
                if math.isnan(fv) or math.isinf(fv):
                    nonfinite += 1
    if nonfinite:
        add(BLOCKER, f"{label}.features",
            f"{nonfinite} значений не конечны (NaN/Inf/нечисловые). "
            "Валидатор отвергнет окно по SCHEMA_BAD_FINITE")


def check_rd_provenance(raw: dict) -> None:
    """Пункт 1 ревью: извлечь rdProvenance и посчитать лаг RD по точкам.

    Лаг = availableAt - расчётное закрытие бара i (windowStart + i*60000 + 60000).
    Отрицательный лаг = RD объявлен доступным до закрытия свечи.
    """
    items = raw.get("items")
    if not isinstance(items, list):
        return
    lags: list[float] = []
    modes: dict[str, int] = {}
    versions: dict[str, int] = {}
    length_bad = 0
    per_symbol: list[tuple[str, float, float, float]] = []

    for it in items:
        if not isinstance(it, dict):
            continue
        prov = it.get("rdProvenance")
        if not isinstance(prov, list):
            continue
        ws = it.get("windowStartTimestamp")
        if ws is None:
            continue
        try:
            ws_i = int(ws)
        except (TypeError, ValueError):
            continue
        if len(prov) != (it.get("expectedPoints") or LOOKBACK_STEPS):
            length_bad += 1
        sym_lags: list[float] = []
        for i, p in enumerate(prov):
            if not isinstance(p, dict):
                continue
            modes[str(p.get("observationMode"))] = modes.get(
                str(p.get("observationMode")), 0) + 1
            versions[str(p.get("rdVersion"))] = versions.get(
                str(p.get("rdVersion")), 0) + 1
            avail = p.get("availableAt")
            if avail is None:
                continue
            try:
                close = ws_i + i * MINUTE_MS + MINUTE_MS
                lag = int(avail) - close
            except (TypeError, ValueError):
                continue
            lags.append(lag)
            sym_lags.append(lag)
        if sym_lags:
            per_symbol.append((str(it.get("symbol")), min(sym_lags),
                               statistics.median(sym_lags), max(sym_lags)))

    if not lags:
        add(NOTE, "rdProvenance", "нет записей происхождения RD — лаг не измеряется")
        return

    neg = sum(1 for x in lags if x < 0)
    late = sum(1 for x in lags if x > MINUTE_MS)
    add(NOTE, "rdProvenance: лаг RD (мс)",
        f"точек={len(lags)}  min={round(min(lags))}  "
        f"медиана={round(statistics.median(lags))}  max={round(max(lags))}  "
        f"среднее={round(statistics.mean(lags))}  "
        f"отрицательных (RD раньше закрытия)={neg}  позже следующего бара (>{MINUTE_MS})={late}")
    add(NOTE, "rdProvenance: observationMode", str(modes))
    add(NOTE, "rdProvenance: rdVersion", str(versions))
    if length_bad:
        add(MISMATCH, "rdProvenance: длина",
            f"{length_bad} окон: len(rdProvenance) != expectedPoints")
    spread = {tuple(round(x) for x in (lo, md, hi)) for _, lo, md, hi in per_symbol}
    if len(per_symbol) > 1 and len(spread) == 1:
        add(NOTE, "rdProvenance: по инструментам",
            f"лаг идентичен по всем {len(per_symbol)} символам окна → provenance "
            "генерируется централизованно, не независимо по инструментам")
    else:
        for sym, lo, md, hi in per_symbol:
            add(NOTE, f"rdProvenance: {sym}",
                f"min={round(lo)}  медиана={round(md)}  max={round(hi)}")


def run_translation(raw: dict, trust: bool) -> contract_ds.TranslationResult:
    env = ExternalEnvelope.model_validate(raw)
    return contract_ds.translate(env, trust_source_ready=trust)


def report_translation(res: contract_ds.TranslationResult, trust: bool) -> list[WindowItem]:
    if not res.envelope_ok:
        add(BLOCKER, f"translate(trust={trust})",
            f"конверт отклонён целиком: {res.envelope_status}/{res.envelope_reason} "
            f"{val(res.envelope_details)}")
        return []
    items: list[WindowItem] = []
    for t in res.items:
        if t.item is not None:
            items.append(t.item)
            add(NOTE, f"translate item#{t.index} ({t.symbol})",
                f"переведён во внутреннее окно; source_state={val(t.details.get('source_state'))}")
        else:
            add(MISMATCH, f"translate item#{t.index} ({t.symbol})",
                f"не переведён: {t.source_status}/{t.source_reason} {val(t.details)}")
    return items


def run_validation(items: list[WindowItem], raw: dict, now_ms: int,
                   allow_any_symbol: bool) -> None:
    if not items:
        add(NOTE, "валидатор", "нечего проверять — адаптер не вернул ни одного окна")
        return

    symbols = {i.symbol for i in items if i.symbol}
    if allow_any_symbol and not symbols:
        symbols = set()

    ctx = ValidationContext(
        allowed_symbols=frozenset(symbols) if allow_any_symbol else frozenset(),
        max_window_age_ms=REFERENCE_VALIDATION["max_window_age_ms"],
        clock_skew_ms=REFERENCE_VALIDATION["clock_skew_ms"],
        rd_lag_ms=REFERENCE_VALIDATION["rd_lag_ms"],
        require_closed_confirmation=REFERENCE_VALIDATION["require_closed_confirmation"],
        require_explicit_timestamps=REFERENCE_VALIDATION["require_explicit_timestamps"],
        now_ms=now_ms,
        timeframe=TIMEFRAME,
        lookback_steps=LOOKBACK_STEPS,
        feature_columns=FEATURE_COLUMNS,
    )

    ga = raw.get("generatedAt")
    env = WindowEnvelope(
        schema_version=SCHEMA_VERSION,
        timeframe=raw.get("timeframe") or TIMEFRAME,
        lookbackSteps=raw.get("lookbackSteps") or LOOKBACK_STEPS,
        featureColumns=list(raw.get("featureColumns") or FEATURE_COLUMNS),
        generatedAt=int(ga) if ga is not None else now_ms,
        items=items,
    )

    outcome = validate_envelope(env, ctx)
    if outcome.envelope_rejected is not None:
        r = outcome.envelope_rejected
        add(BLOCKER, "валидатор (конверт)",
            f"отклонён: {getattr(r.status, 'value', r.status)}/"
            f"{getattr(r.reason, 'value', r.reason)} {val(r.details)}")
    for idx, r in outcome.rejected:
        add(MISMATCH, f"валидатор item#{idx}",
            f"{getattr(r.status, 'value', r.status)}/"
            f"{getattr(r.reason, 'value', r.reason)} {val(r.details)}")
    for idx, v in outcome.validated:
        add(NOTE, f"валидатор item#{idx}",
            f"принято (READY): symbol={val(v.symbol)}, "
            f"array={v.array.shape}, num_points={v.num_points}, "
            f"окно [{v.window_start_ms}..{v.window_end_ms}]")

    if allow_any_symbol:
        add(NOTE, "проверка инструмента",
            "ПРОПУЩЕНА намеренно (--allow-any-symbol). Список допустимых "
            "инструментов в main отсутствует: manifests/dataset-manifest.json "
            "не опубликован ролью DATA, поэтому сверку symbol нельзя выполнить")

    add(NOTE, "непрерывность баров",
        "СВЕРКА ДЕКЛАРАТИВНА. Адаптер выводит timestamps арифметически из "
        "windowStart (contract_ds._derive_timestamps), поэтому проверка шага "
        "в валидаторе всегда видит ровно 60000 мс. Реальная непрерывность "
        "баров источника через /ds/infer не проверяется")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Проверка сырого ответа API заказчика против контракта API "
                    "(только чтение: схема и валидатор не изменяются)")
    ap.add_argument("path", help="JSON-файл с сырым ответом /api/ml/ds/feature-windows")
    ap.add_argument("--now-ms", type=int, default=None,
                    help="время отсчёта для проверки свежести (по умолчанию — сейчас)")
    ap.add_argument("--allow-any-symbol", action="store_true",
                    help="не проверять symbol по списку инструментов "
                         "(dataset-manifest.json не опубликован)")
    ap.add_argument("--force-generated-at", metavar="MS", type=int, default=None,
                    help="подставить int-значение вместо generatedAt, если пришёл "
                         "неподходящий тип. Диагностика только: файл не меняется, "
                         "расхождение по-прежнему фиксируется как BLOCKER")
    args = ap.parse_args()

    text = Path(args.path).read_text(encoding="utf-8-sig")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        print(f"BLOCKER: файл не является JSON: {exc}")
        return 2

    now_ms = args.now_ms if args.now_ms is not None else int(time.time() * 1000)

    print("=" * 78)
    print("ПРОВЕРКА СООТВЕТСТВИЯ РЕАЛЬНЫХ ДАННЫХ ЗАКАЗЧИКА КОНТРАКТУ API")
    print(f"файл: {args.path}")
    print(f"now_ms = {now_ms}"
          + (" (задан явно)" if args.now_ms is not None else " (системное время)"))
    print("режим: только чтение, схема и валидатор не изменяются")
    print("режим валидации: REFERENCE/DEFAULT (не настройки работающего сервиса):")
    for k, v in REFERENCE_VALIDATION.items():
        print(f"    {k}={v}")
    print("=" * 78)

    check_top_level(raw)
    if isinstance(raw, dict):
        check_envelope_fields(raw)
        if isinstance(raw.get("items"), list):
            for i, it in enumerate(raw["items"]):
                check_item(i, it)
        check_rd_provenance(raw)

        ga = raw.get("generatedAt")
        ga_unusable = isinstance(ga, str) or (ga is not None and not isinstance(ga, int))

        chain_raw = raw
        if ga_unusable and args.force_generated_at is not None:
            chain_raw = dict(raw)
            chain_raw["generatedAt"] = args.force_generated_at
            add(NOTE, "--force-generated-at",
                f"подставлен {args.force_generated_at} вместо {val(ga)} только для "
                "продолжения диагностики; исходный файл не изменён, расхождение "
                "остаётся зафиксированным как BLOCKER")
        elif ga_unusable:
            add(NOTE, "дальнейшая цепочка",
                "ПРОПУЩЕНО: конверт не валидируется из-за generatedAt. Передайте "
                "--force-generated-at <мс>, чтобы проверить остальные поля")

        for trust in (False, True):
            print(f"\n--- translate(trust_source_ready={trust}) "
                  f"{'[прод-дефолт]' if not trust else '[старое поведение]'} ---")
            if ga_unusable and args.force_generated_at is None:
                continue
            try:
                res = run_translation(chain_raw, trust)
            except Exception as exc:
                add(BLOCKER, f"translate(trust={trust})",
                    f"исключение {type(exc).__name__}: {exc}")
                continue
            items = report_translation(res, trust)
            if not trust and items:
                run_validation(items, chain_raw, now_ms, args.allow_any_symbol)

    print("\n" + "=" * 78)
    print("НАХОДКИ")
    print("=" * 78)
    order = {BLOCKER: 0, MISMATCH: 1, NOTE: 2}
    for level, what, detail in sorted(findings, key=lambda f: (order[f[0]], f[1])):
        print(f"[{level:8}] {what}: {detail}")

    counts = {lvl: sum(1 for f in findings if f[0] == lvl) for lvl in order}
    print("\n" + "-" * 78)
    print(f"ИТОГО: BLOCKER={counts[BLOCKER]}  MISMATCH={counts[MISMATCH]}  "
          f"NOTE={counts[NOTE]}")
    print("-" * 78)
    if counts[BLOCKER]:
        print("ВЫВОД: реальные данные НЕ проходят текущий контракт без доработок.")
    elif counts[MISMATCH]:
        print("ВЫВОД: контракт проходит, но есть расхождения, требующие решения.")
    else:
        print("ВЫВОД: расхождений не обнаружено.")
    return 1 if counts[BLOCKER] else 0


if __name__ == "__main__":
    raise SystemExit(main())
