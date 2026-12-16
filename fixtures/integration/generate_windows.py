import json
from pathlib import Path

from src.service.schemas import (
    WindowEnvelope,
    WindowItem,
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    MINUTE_MS,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "windows"
END_TIMESTAMP = 1790812800000


def make_window(
    num_points=LOOKBACK_STEPS,
    age_ms=1000,
    gap=False,
    closed=True,
):
    # Формируем временные отметки
    timestamps = [
        END_TIMESTAMP - (num_points - 1 - i) * MINUTE_MS
        for i in range(num_points)
    ]

    if gap:
        timestamps[0] -= MINUTE_MS

    # Формируем искусственные значения признаков
    features = []

    for i in range(num_points):
        price = 100 + i * 0.1

        features.append([
            0.5,                  # rd_value
            round(price, 2),      # open
            round(price + 0.2, 2),  # high
            round(price - 0.2, 2),  # low
            round(price + 0.1, 2),  # close
            100.0 + i,            # volume
        ])

    item = WindowItem(
        symbol="TEST",
        numPoints=num_points,
        windowStartTimestamp=timestamps[0],
        windowEndTimestamp=timestamps[-1],
        features=features,
        timestamps=timestamps,
        lastBarClosed=closed,
        lastBarComplete=closed,
    )

    return WindowEnvelope(
        generatedAt=END_TIMESTAMP + MINUTE_MS + age_ms,
        featureColumns=list(FEATURE_COLUMNS),
        items=[item],
    )


# Создаём тестовые сценарии
scenarios = {
    "ready": make_window(),
    "warmup": make_window(num_points=30),
    "stale": make_window(age_ms=20 * MINUTE_MS - MINUTE_MS),
    "gap": make_window(gap=True),
    "incomplete": make_window(
        closed=False,
        age_ms=-30_000,
    ),
}

# Сохраняем входные сообщения
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for name, envelope in scenarios.items():
    path = OUTPUT_DIR / f"{name}.json"

    path.write_text(
        json.dumps(envelope.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"{name}.json: created")
