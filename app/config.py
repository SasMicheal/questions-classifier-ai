"""Configurations"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Env setting"""

    openai_api_key: str | None = None
    openai_model: str | None = None
    openai_temperature: float | None = None
    openai_base_url: str | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings():
    """Read settings"""
    return Settings()
