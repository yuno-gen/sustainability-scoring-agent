"""Pydantic schemas for the public API and internal data contracts."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


SustainabilitySentiment = Literal["positive", "neutral", "negative"]


class ProductInput(BaseModel):
    """Input payload describing a single product."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    product_name: str = Field(..., min_length=1, max_length=200)
    materials: List[str] = Field(..., min_length=1, max_length=50)
    manufacturing_process: str = Field(..., min_length=3, max_length=4000)
    carbon_footprint: float = Field(
        ...,
        ge=0.0,
        le=1000.0,
        description="Estimated kg CO2-equivalent per produced unit.",
    )
    recyclability_rate: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Percentage (0-100) of the product that is recyclable.",
    )
    supply_chain_notes: str = Field(..., min_length=3, max_length=8000)

    @field_validator("materials")
    @classmethod
    def _normalise_materials(cls, value: List[str]) -> List[str]:
        cleaned: list[str] = []
        for raw in value:
            if not isinstance(raw, str):
                raise ValueError("materials must be a list of strings")
            material = raw.strip().lower()
            if not material:
                raise ValueError("material entries must be non-empty")
            cleaned.append(material)
        return cleaned


class BatchProductInput(BaseModel):
    """Batch input payload."""

    model_config = ConfigDict(extra="forbid")

    products: List[ProductInput] = Field(..., min_length=1, max_length=100)


class LLMReasoning(BaseModel):
    """Structured output from the LLM reasoning module."""

    model_config = ConfigDict(extra="ignore")

    risk_flags: List[str] = Field(default_factory=list)
    sustainability_sentiment: SustainabilitySentiment = "neutral"
    explanation: str = Field(default="")
    detected_keywords: List[str] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """Internal breakdown that feeds the explainability module."""

    model_config = ConfigDict(extra="ignore")

    model_score: float
    rule_adjustment: float
    final_score: float
    contributing_factors: List[str]


class ScoreResponse(BaseModel):
    """Response payload for the ``/score`` endpoint."""

    model_config = ConfigDict(extra="forbid")

    product_name: str
    sustainability_score: int = Field(..., ge=0, le=100)
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str
    risk_flags: List[str] = Field(default_factory=list)
    sustainability_sentiment: SustainabilitySentiment = "neutral"
    breakdown: ScoreBreakdown


class BatchScoreResponse(BaseModel):
    """Response payload for the batch scoring endpoint."""

    model_config = ConfigDict(extra="forbid")

    results: List[ScoreResponse]


class HealthResponse(BaseModel):
    """Response payload for the ``/health`` endpoint."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    model_loaded: bool
    llm_enabled: bool


class TrainRequest(BaseModel):
    """Optional request body for the ``/train`` endpoint."""

    model_config = ConfigDict(extra="forbid")

    n_samples: int = Field(default=2000, ge=200, le=20000)
    random_state: int = Field(default=42, ge=0, le=2**31 - 1)
    persist: bool = Field(default=True)


class TrainResponse(BaseModel):
    """Response payload for the ``/train`` endpoint."""

    model_config = ConfigDict(extra="forbid")

    n_samples: int
    train_r2: float
    test_r2: float
    test_mae: float
    test_rmse: float
    model_path: Optional[str] = None


class ErrorResponse(BaseModel):
    """Generic error payload."""

    model_config = ConfigDict(extra="forbid")

    detail: str
