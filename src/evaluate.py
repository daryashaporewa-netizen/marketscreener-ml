"""ML-06: оценка на holdout (один раз) + reports/evaluation.md.

Метрики (критерий 3 ТЗ): P/R/F1 по классам, confusion matrix, precision
переключений (false switch rate), длительность состояний, ЗАДЕРЖКА (delay):
среднее число баров между сменой истинного состояния и первым совпадением
предсказания с новым состоянием. Сравнение: majority, rule-based, LightGBM.

CLI:
    python -m src.evaluate --data fixtures/data/synthetic_1m.csv \
        --model artifacts/model_direction.txt --out reports/evaluation.md
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np

from src.baselines import rule_based_predict
from src.labels.direction import DEFAULT_LABEL_MODE, LABEL_MODES
from src.split import time_split
from src.train import _load_config, prepare_dataset

CLASS_NAMES = ["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]


def _prf(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> list[dict]:
    rows = []
    for i, name in enumerate(names):
        mask_true = y_true == i
        mask_pred = y_pred == i
        tp = int((mask_true & mask_pred).sum())
        precision = tp / max(mask_pred.sum(), 1)
        recall = tp / max(mask_true.sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        support = int(mask_true.sum())
        rows.append(
            {
                "class": name,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": support,
            }
        )
    return rows


def _false_switch_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Доля переключений предсказания, не подтверждённых сменой истинного состояния."""
    n = len(y_true)
    if n < 2:
        return 0.0
    pred_switch = y_pred[1:] != y_pred[:-1]
    true_switch = y_true[1:] != y_true[:-1]
    if not pred_switch.any():
        return 0.0
    return float((pred_switch & ~true_switch).sum() / pred_switch.sum())


def _state_durations(y: np.ndarray) -> dict[str, float]:
    """Средняя длительность состояний (баров)."""
    out = {}
    for cls in range(3):
        runs, length = [], None
        for v in y:
            if v == cls:
                length = (length or 0) + 1
            else:
                if length:
                    runs.append(length)
                length = None
        if length:
            runs.append(length)
        out[CLASS_NAMES[cls]] = round(float(np.mean(runs)), 2) if runs else 0.0
    return out


def delay_metric(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Задержка (критерий 3 ТЗ): для каждой смены истинного состояния — число
    баров до первого совпадения предсказания с новым состоянием."""
    events = []
    for i in range(1, len(y_true)):
        if y_true[i] != y_true[i - 1]:
            new_state = y_true[i]
            lag = 0
            for j in range(i, min(len(y_true), i + 60)):
                if y_pred[j] == new_state:
                    lag = j - i
                    break
            else:
                lag = -1  # не догнал в горизонте 60 баров
            events.append(lag)
    if not events:
        return {"mean_delay_bars": 0.0, "median_delay_bars": 0.0, "events": 0, "missed_60": 0}
    hits = [e for e in events if e >= 0]
    return {
        "mean_delay_bars": round(float(np.mean(hits)), 2) if hits else -1,
        "median_delay_bars": round(float(np.median(hits)), 2) if hits else -1,
        "events": len(events),
        "missed_60": len(events) - len(hits),
    }


def evaluate_model(
    data_path: str,
    model_path: str,
    cfg: dict | None = None,
    labels_path: str | None = None,
    label_mode: str = DEFAULT_LABEL_MODE,
    rd_mode: str = "on",
) -> dict:
    cfg = cfg or _load_config()
    model = lgb.Booster(model_file=model_path)
    feat_names = list(model.feature_name())
    m, _ = prepare_dataset(
        data_path, labels_path, label_mode, feat_names=feat_names, rd_mode=rd_mode
    )
    splits = time_split(
        m,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        embargo_bars=cfg["split"]["embargo_bars"],
    )
    test = splits["test"]
    y_true = test["y"].to_numpy()

    proba = np.asarray(model.predict(test[feat_names]))
    y_pred_lgbm = np.argmax(proba, axis=1)

    y_pred_majority = np.full(len(test), int(Counter(splits["train"]["y"]).most_common(1)[0][0]))

    feats_test = test[feat_names]
    y_pred_rule = rule_based_predict(feats_test)

    results = {}
    for name, y_pred in [
        ("majority_baseline", y_pred_majority),
        ("rule_based", y_pred_rule),
        ("lightgbm", y_pred_lgbm),
    ]:
        results[name] = {
            "prf": _prf(y_true, y_pred, CLASS_NAMES),
            "macro_f1": round(
                float(np.mean([r["f1"] for r in _prf(y_true, y_pred, CLASS_NAMES)])), 4
            ),
            "false_switch_rate": round(_false_switch_rate(y_true, y_pred), 4),
            "state_durations": _state_durations(y_pred),
            "delay": delay_metric(y_true, y_pred),
        }
    return {
        "test_rows": int(len(test)),
        "results": results,
        "_y_true": y_true,
        "_y_pred_lgbm": y_pred_lgbm,
    }


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    lines = ["| true \\ pred | " + " | ".join(CLASS_NAMES) + " |"]
    lines.append("|---" * 4 + "|")
    for i, name in enumerate(CLASS_NAMES):
        lines.append(f"| **{name}** | " + " | ".join(str(int(x)) for x in cm[i]) + " |")
    return "\n".join(lines)


def write_report(
    data_path: str,
    model_path: str,
    out_path: str,
    labels_path: str | None = None,
    label_mode: str = DEFAULT_LABEL_MODE,
    rd_mode: str = "on",
) -> dict:
    cfg = _load_config()
    metrics = evaluate_model(
        data_path, model_path, labels_path=labels_path, label_mode=label_mode, rd_mode=rd_mode
    )
    now = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    lines = ["# Отчёт оценки — direction-state 1m (часть 1)", ""]
    lines.append(f"Сформировано: {now}")
    lines.append(f"- Данные: `{data_path}`")
    lines.append(f"- Модель: `{model_path}`")
    lines.append(f"- Режим меток: {label_mode}")
    lines.append(
        f"- Split: time-based per instrument, embargo={cfg['split']['embargo_bars']} баров "
        "(configs/training.yaml)"
    )
    lines.append(f"- Строк в test (holdout): {metrics['test_rows']}")
    lines.append("")
    lines.append("## Сравнение методов (критерий 3)")
    lines.append("")
    lines.append("| Метод | macro F1 | false switch rate | delay (mean, баров) | events |")
    lines.append("|---|---|---|---|---|")
    for name, r in metrics["results"].items():
        d = r["delay"]
        lines.append(
            f"| {name} | {r['macro_f1']} | {r['false_switch_rate']} "
            f"| {d['mean_delay_bars']} | {d['events']} |"
        )
    lines.append("")
    lines.append("## LightGBM: P/R/F1 по классам")
    lines.append("")
    lines.append("| класс | precision | recall | F1 | support |")
    lines.append("|---|---|---|---|---|")
    for r in metrics["results"]["lightgbm"]["prf"]:
        lines.append(
            f"| {r['class']} | {r['precision']} | {r['recall']} | {r['f1']} | {r['support']} |"
        )
    lines.append("")
    lines.append("## Confusion matrix (LightGBM, test)")
    lines.append("")
    lines.append(_confusion_matrix(metrics["_y_true"], metrics["_y_pred_lgbm"]))
    lines.append("")
    lines.append("## Длительность состояний (баров, предсказания LightGBM)")
    lines.append("")
    lines.append(str(metrics["results"]["lightgbm"]["state_durations"]))
    lines.append("")
    lines.append("## Задержка (критерий 3)")
    lines.append("")
    d = metrics["results"]["lightgbm"]["delay"]
    lines.append(
        f"Средняя задержка до совпадения с новым состоянием: {d['mean_delay_bars']} баров; "
        f"медиана: {d['median_delay_bars']}; событий смены состояния: {d['events']}; "
        f"не догнали за 60 баров: {d['missed_60']}."
    )
    lines.append("")
    lines.append("## Интерпретация")
    lines.append("")
    lines.append(
        "Отчёт пересобирается тем же скриптом (python -m src.evaluate) при смене "
        "данных или параметров; отрицательные результаты фиксируются и объясняются "
        "(допустимо по ТЗ). Финальная оценка test (holdout) — один раз, после выбора "
        "модели на val."
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--labels", default=None, help="parquet с метками (DATA-04/05); по умолчанию автодетект"
    )
    p.add_argument(
        "--label-mode",
        default=DEFAULT_LABEL_MODE,
        choices=sorted(LABEL_MODES),
        help="правила меток: v1.1.0 (пайплайн DATA) или v1.0.1 (базлайн A/B)",
    )
    p.add_argument("--out", default="reports/evaluation.md")
    p.add_argument(
        "--rd-mode",
        default="on",
        choices=["on", "off", "lag1", "robust"],
        help="WS-2: должен совпадать с rd_mode при обучении модели (on/off/lag1/robust)",
    )
    a = p.parse_args()
    write_report(a.data, a.model, a.out, a.labels, a.label_mode, rd_mode=a.rd_mode)
    print(f"report saved: {a.out} (rd_mode: {a.rd_mode})")


if __name__ == "__main__":
    main()
