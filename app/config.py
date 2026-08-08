"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    """Base configuration."""

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'dev.db'}")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

    DISCOVERY_MODEL = os.getenv("DISCOVERY_MODEL", "gpt-4o")
    SCORING_MODEL = os.getenv("SCORING_MODEL", "gpt-4o-mini")
    RECOMMENDATION_MODEL = os.getenv("RECOMMENDATION_MODEL", "claude-sonnet-4-20250514")

    DATAFORSEO_LOGIN = os.getenv("DATAFORSEO_LOGIN", "")
    DATAFORSEO_PASSWORD = os.getenv("DATAFORSEO_PASSWORD", "")
    DATAFORSEO_BASE_URL = os.getenv("DATAFORSEO_BASE_URL", "https://api.dataforseo.com")
    DATAFORSEO_LOCATION_CODE = int(os.getenv("DATAFORSEO_LOCATION_CODE", "2840"))
    DATAFORSEO_LANGUAGE_CODE = os.getenv("DATAFORSEO_LANGUAGE_CODE", "en")

    RATELIMIT_DEFAULT = os.getenv("RATELIMIT_DEFAULT", "100 per hour")
    PIPELINE_RATELIMIT = os.getenv("PIPELINE_RATELIMIT", "5 per minute")
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI", "memory://")

    # When true, use deterministic mock LLM + DataForSEO (no real API keys needed).
    # Also auto-enabled when LLM/DataForSEO credentials are missing.
    MOCK_EXTERNAL_APIS = os.getenv("MOCK_EXTERNAL_APIS", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    @classmethod
    def should_use_mocks(cls) -> bool:
        if cls.MOCK_EXTERNAL_APIS:
            return True
        has_llm = bool(cls.OPENAI_API_KEY) or bool(cls.ANTHROPIC_API_KEY)
        has_seo = bool(cls.DATAFORSEO_LOGIN) and bool(cls.DATAFORSEO_PASSWORD)
        return not (has_llm and has_seo)


class DevelopmentConfig(Config):
    DEBUG = True


class TestingConfig(Config):
    TESTING = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    MOCK_EXTERNAL_APIS = True
    OPENAI_API_KEY = ""
    ANTHROPIC_API_KEY = ""
    DATAFORSEO_LOGIN = ""
    DATAFORSEO_PASSWORD = ""


class ProductionConfig(Config):
    DEBUG = False


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(name: str | None = None) -> type[Config]:
    env = name or os.getenv("FLASK_ENV", "development")
    return config_by_name.get(env, DevelopmentConfig)
