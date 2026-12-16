from pathlib import Path

from src.service.schemas import WindowEnvelope


FIXTURES_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "integration"
    / "windows"
)


def load_window(scenario: str) -> WindowEnvelope:
    """Загружает синтетическое входное окно."""
    path = FIXTURES_DIR / f"{scenario}.json"

    if not path.is_file():
        raise FileNotFoundError(f"Сценарий не найден: {scenario}")

    return WindowEnvelope.model_validate_json(
        path.read_text(encoding="utf-8")
    )