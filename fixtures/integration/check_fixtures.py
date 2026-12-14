import json
from pathlib import Path

from schemas import (
    ItemResult,
    DirectionPrediction,
    make_idempotency_key,
)

fixtures = Path(__file__).resolve().parent

# Проверяем выходные сообщения
for path in sorted(fixtures.glob("*.json")):
    if path.name == "duplicate.json":
        continue

    result = ItemResult.model_validate_json(path.read_text())
    result.assert_no_prediction()

    print(f"{path.name}: OK")

# Проверяем корректность прогноза
result = ItemResult.model_validate_json(
    (fixtures / "ready.json").read_text()
)

prediction = DirectionPrediction(
    state=result.state,
    confidence=result.confidence,
    probabilities=result.probabilities,
    reason=result.reason,
)

prediction.check_self_consistent()
print("Prediction: OK")

# Проверяем ключ идемпотентности
key = make_idempotency_key(
    result.symbol,
    result.timeframe,
    result.windowEndTimestamp,
    result.model_version,
)

assert key == result.idempotency_key
print("Idempotency key: OK")

# Проверяем сценарий повторной обработки
scenario = json.loads(
    (fixtures / "duplicate.json").read_text()
)

result = ItemResult.model_validate_json(
    (fixtures / scenario["fixture"]).read_text()
)

keys = [
    make_idempotency_key(
        result.symbol,
        result.timeframe,
        result.windowEndTimestamp,
        result.model_version,
    )
    for _ in range(scenario["repeat_count"])
]

assert all(key == result.idempotency_key for key in keys)
assert len(set(keys)) == scenario["expected_unique_results"]

print("Duplicate fixture: OK")
print("All checks passed")