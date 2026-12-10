"""Настройки приложения из .env и переменных окружения."""

import os
from pathlib import Path

from dotenv import dotenv_values


def load_settings(env_file: str | Path = '.env') -> dict[str, str]:
    """Явные переменные окружения имеют приоритет, даже если они пустые."""
    file_values = dotenv_values(env_file, interpolate=False)
    settings = {key: value for key, value in file_values.items() if value is not None}
    settings.update(os.environ)
    return settings
