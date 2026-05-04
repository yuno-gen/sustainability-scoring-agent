"""Sustainability scoring endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.logger import get_logger
from app.schemas import (
    BatchProductInput,
    BatchScoreResponse,
    ErrorResponse,
    ProductInput,
    ScoreResponse,
)
from app.services.scoring_pipeline import get_scoring_pipeline

logger = get_logger(__name__)

router = APIRouter(tags=["scoring"])


@router.post(
    "/score",
    response_model=ScoreResponse,
    summary="Score a single product",
    responses={500: {"model": ErrorResponse}},
)
def score_product(payload: ProductInput) -> ScoreResponse:
    """Compute the sustainability score for a single product."""

    try:
        pipeline = get_scoring_pipeline()
        return pipeline.score(payload)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to score product '%s'", payload.product_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring failed: {exc}",
        ) from exc


@router.post(
    "/score/batch",
    response_model=BatchScoreResponse,
    summary="Score a batch of products",
    responses={500: {"model": ErrorResponse}},
)
def score_batch(payload: BatchProductInput) -> BatchScoreResponse:
    """Compute sustainability scores for up to 100 products in one call."""

    try:
        pipeline = get_scoring_pipeline()
        results = pipeline.score_batch(list(payload.products))
        return BatchScoreResponse(results=results)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Batch scoring failed (n=%d)", len(payload.products))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch scoring failed: {exc}",
        ) from exc
