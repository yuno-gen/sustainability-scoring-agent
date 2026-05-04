"""Application configuration.

Loads runtime configuration from environment variables (with optional
``.env`` support) and exposes it via a strongly-typed :class:`Settings`
object. Defaults are chosen so the project runs out of the box even
without an OpenAI API key (the LLM service falls back to a deterministic
heuristic in that case).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # noqa: BLE001 - dotenv is optional at runtime
    pass

from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    """Strongly-typed runtime configuration."""

    app_name: str = Field(default="AI-Driven Sustainability Scoring Agent")
    app_version: str = Field(default="1.0.0")
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))

    openai_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    openai_embedding_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    openai_request_timeout: float = Field(
        default_factory=lambda: float(os.getenv("OPENAI_REQUEST_TIMEOUT", "20"))
    )

    model_path: Path = Field(
        default_factory=lambda: Path(os.getenv("MODEL_PATH", str(MODELS_DIR / "scoring_model.joblib")))
    )
    synthetic_dataset_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("SYNTHETIC_DATASET_PATH", str(DATA_DIR / "synthetic_dataset.csv"))
        )
    )

    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    log_json: bool = Field(default_factory=lambda: os.getenv("LOG_JSON", "false").lower() == "true")

    rule_carbon_penalty_threshold: float = Field(default=10.0)
    rule_recyclability_bonus_threshold: float = Field(default=70.0)
    rule_max_adjustment: float = Field(default=15.0)

    @property
    def llm_enabled(self) -> bool:
        """Return ``True`` if a real LLM call should be attempted."""

        return bool(self.openai_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""

    return Settings()
