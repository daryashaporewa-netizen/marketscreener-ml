from src.service.schemas import (
    ItemResult,
    WindowEnvelope,
    WindowStatus,
    DirectionPrediction,
    MINUTE_MS,
    make_idempotency_key,
)


def receive_result(
    payload: dict,
    window: WindowEnvelope,
) -> ItemResult:
    """Проверяет результат и его привязку к исходному окну."""
    result = ItemResult.model_validate(payload)

    if result.timeframe != window.timeframe:
        raise ValueError("Таймфрейм не совпадает")

    if result.schema_version != window.schema_version:
        raise ValueError("Версия контракта не совпадает")

    matching_items = [
        item for item in window.items
        if item.symbol == result.symbol
        and item.windowStartTimestamp == result.windowStartTimestamp
        and item.windowEndTimestamp == result.windowEndTimestamp
        and item.numPoints == result.numPoints
    ]

    if len(matching_items) != 1:
        raise ValueError("Результат не связан с однозначным исходным окном")

    result.assert_no_prediction()

    if result.status == WindowStatus.READY:
        if (
            result.generatedAt is None
            or result.generatedAt < result.windowEndTimestamp + MINUTE_MS
        ):
            raise ValueError("READY сформирован до закрытия последней свечи")

        prediction = DirectionPrediction(
            state=result.state,
            confidence=result.confidence,
            probabilities=result.probabilities,
            reason=result.reason,
        )
        prediction.check_self_consistent()

        if not result.model_version:
            raise ValueError("Не указана версия модели")

        expected_key = make_idempotency_key(
            result.symbol,
            result.timeframe,
            result.windowEndTimestamp,
            result.model_version,
        )

        if result.idempotency_key != expected_key:
            raise ValueError("Некорректный ключ идемпотентности")

    return result
