"""Optional model retraining endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.config import get_settings
from app.logger import get_logger
from app.schemas import ErrorResponse, TrainRequest, TrainResponse
from app.services.scoring_model import ScoringModel, reset_default_model
from app.services.scoring_pipeline import reset_scoring_pipeline

logger = get_logger(__name__)

router = APIRouter(tags=["training"])


@router.post(
    "/train",
    response_model=TrainResponse,
    summary="Retrain the predictive scoring model on synthetic data",
    responses={500: {"model": ErrorResponse}},
)
def train_model(payload: TrainRequest | None = None) -> TrainResponse:
    """Regenerate synthetic data, retrain the model and persist it."""

    payload = payload or TrainRequest()
    settings = get_settings()
    try:
        model = ScoringModel()
        metrics = model.train(
            n_samples=payload.n_samples,
            random_state=payload.random_state,
        )
        saved_path: str | None = None
        if payload.persist:
            saved_path = str(model.save(settings.model_path))
            reset_default_model()
            reset_scoring_pipeline()

        return TrainResponse(
            n_samples=metrics.n_samples,
            train_r2=round(metrics.train_r2, 4),
            test_r2=round(metrics.test_r2, 4),
            test_mae=round(metrics.test_mae, 4),
            test_rmse=round(metrics.test_rmse, 4),
            model_path=saved_path,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {exc}",
        ) from exc
