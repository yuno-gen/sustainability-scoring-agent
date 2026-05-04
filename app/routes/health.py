"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.schemas import HealthResponse
from app.services.llm_service import get_llm_service
from app.services.scoring_model import get_scoring_model

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health() -> HealthResponse:
    """Return basic operational information about the service."""

    settings = get_settings()
    try:
        model = get_scoring_model(auto_train=False)
        model_loaded = model.is_trained
    except Exception:  # noqa: BLE001
        model_loaded = False

    llm_enabled = get_llm_service().is_live
    status = "ok" if model_loaded else "degraded"
    return HealthResponse(
        status=status,
        version=settings.app_version,
        model_loaded=model_loaded,
        llm_enabled=llm_enabled,
    )
