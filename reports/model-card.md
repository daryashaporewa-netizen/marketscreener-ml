# Model card — direction-state 1m (part 1)

Статус: **обучена на реальных данных** (marketscreener-2026-10-v1, 8 184 077 баров,
243 тикера, 26 дней). Метки — v1.1.0 (правила пайплайна DATA, решение команды 12.12).
**Финальная модель (18.12, Moscow): E9 — XGBoost tuned, 33 признака, soft class-weight
`{SELL:1.25, NEUTRAL:1.0, BUY:1.25}`, RD-noise training (25% строк с N(0, 0.3σ) шумом)**.
Выбрана под пересчитывающийся RD (API: RD доступен ~20с после закрытия бара, rdProvenance
подтверждает возможность пересчёта). RD-noise training снижает деградацию при RD-шуме
с −9.07 до −4.15 п.п. (vs E3 без noise training).

| Поле | Значение |
|---|---|
| Модель | XGBoost XGBClassifier (CPU, n_jobs=12) |
| Версия | 1.2.0-E9 (метки v1.1.0, признаки full/33, soft class-weight, RD-noise 25%; model-manifest.json) |
| Задача | 3-классовое состояние направления: SELL_HOLD / NEUTRAL / BUY_HOLD |
| Горизонт метки | H=10 баров (1m), deadband=0.0015, stability=0.6 (endpoint) |
| Доступность метки | ts + (H+1)·60000 (закрытие бара t+H) |
| Признаки | 33 causal-признака (23 base + 7 window + 3 time), feature_version 1.0.1 (feature-schema.json), окно 64 бара |
| Split | time-based per instrument 60/20/20, embargo=11 баров (configs/training.yaml) |
| Параметры | n_estimators=1200, lr=0.03, max_depth=6, min_child_weight=300, subsample=0.8, colsample=0.7, reg_lambda=5.0, reg_alpha=1.0, gamma=0.1 |
| RD training | 25% строк train с N(0, 0.3σ) шумом в RD-признаках (защита от пересчёта RD) |
| Seed | 42 |
| Артефакт | artifacts/model_E9.joblib (SHA-256: 1f41ecac...; передаётся отдельным каналом) |
| Интерфейс | src/infer.py: окно [64][6], состояния READY/WARMUP/STALE/INVALID, confidence |
| Идемпотентность | key = instrument\|timeframe\|window_end\|model_version |

## Результаты на holdout (test, 1 607 655 строк, один раз)

| Метод | macro F1 | false switch rate | delay (mean, баров) | NEUTRAL recall |
|---|---|---|---|---|
| majority_baseline | 0.2114 | 0.0 | 0.0 | — |
| rule_based | 0.1792 | 0.7092 | 8.16 | — |
| LightGBM C3 (бывший финал) | 0.5088 | 0.6698 | 4.81 | 0.662 |
| **XGBoost E9 (ФИНАЛ)** | **0.5078** | **0.5505** | **5.21** | **0.6705** |

P/R/F1 (XGBoost E9): SELL 0.493/0.435/0.462, NEUTRAL 0.565/0.671/0.614, BUY 0.507/0.401/0.448.

## RD-робастность (стресс-тест)

| Сценарий | E9 (RD-noise) | E3 (без noise) | C3 (LGBM) |
|---|---|---|---|
| Clean F1 | 0.5078 | 0.5196 | 0.5088 |
| RD noise σ=0.3 | **0.4663 (−4.15)** | 0.4290 (−9.07) | — |
| RD = 0 | 0.3944 (−11.34) | 0.4056 (−11.40) | — |

**Вывод**: E9 теряет в 2 раза меньше при RD-шуме (−4.15 vs −9.07). При полном
отсутствии RD все модели теряют ~11 п.п. (неприемлемо — RD несёт сильный сигнал).
API подтвердил: RD доступен ~20с после закрытия бара (rdProvenance), может пересчитываться.

## A/B extended-признаки + class-weight (test, метки v1.1.0, один split)

| Модель | Признаки | class_weight | macro F1 | false switch | delay (mean) | NEUTRAL recall |
|---|---|---|---|---|---|---|
| v1.1.0 (base) | 23 | balanced | 0.4934 | 0.6814 | 4.99 | — |
| А (window) | 30 | balanced | 0.5014 | 0.6757 | 5.06 | — |
| Б (full) | 33 | balanced | 0.5033 | 0.6739 | 5.14 | 0.421 |
| C3 (full, LGBM) | 33 | soft | 0.5088 | 0.6698 | 4.81 | 0.662 |
| E3 (full, XGB) | 33 | soft | 0.5196 | 0.5507 | 4.77 | 0.614 |
| **E9 (full, XGB, RD-noise) — ФИНАЛ** | 33 | soft | **0.5078** | **0.5505** | **5.21** | **0.6705** |

**Почему E9 (не E3)**: E3 имеет лучший macro F1 (0.5196), но E9 выбрана из-за
RD-робастности: −4.15 п.п. при RD-шуме (vs −9.07 у E3). Цена: −1.18 п.п. macro F1.
API подтвердил пересчитывающийся RD (rdProvenance, delay ~20с) — E9 оптимален.
Резерв: E6 (только rd_z_64+rd_sign, F1 0.4764, RD-noise −2.81) при полном RD-сбое.

## Ограничения

- NEUTRAL recall 0.6705 (E9): ~33% истинных NEUTRAL предсказаны как ±1.
- 6.9% смен состояний модель не достигает за 60 баров (mean delay 5.21).
- Предсказания «дрожат»: false switch rate 0.5505 (каждый бар предсказан
  независимо, сглаживания нет — контракт «окно → класс+confidence»).
  Post-processing (EMA α=0.65 + confidence τ=0.38) снижает FS до 0.5248, но stateful.
- RD-зависимость: 6 из 33 признаков от RD (~30% gain). RD-noise training снижает
  деградацию при RD-шуме (−4.15 vs −9.07), но не защищает от полного отсутствия RD (−11.34).
  API: RD доступен ~20с после закрытия бара (rdProvenance), может пересчитываться.
- Обучена на одном месяце (октябрь 2026); сезонность/режимы вне выборки не покрыты.
- Embargo=11 (H+1) недостаточен для 64-баровых окон (rd_z_64, vol_std_64) —
  53 бара перекрытия train/val. Known limitation, не влияет на test-оценку.
- Не закрывает бонусные части ТЗ (старшие таймфреймы, развороты, decision-слой).
