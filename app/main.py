"""FastAPI application factory and entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.logger import get_logger
from app.routes import health as health_routes
from app.routes import scoring as scoring_routes
from app.routes import train as train_routes
from app.services.scoring_pipeline import get_scoring_pipeline

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan hook: warm up the scoring pipeline."""

    settings = get_settings()
    logger.info(
        "Starting %s v%s (environment=%s, llm_enabled=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.llm_enabled,
    )
    try:
        get_scoring_pipeline()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to warm up scoring pipeline: %s", exc)
    yield
    logger.info("Shutting down %s.", settings.app_name)


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""

    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI-Driven Sustainability Scoring Agent. Combines an XGBoost / "
            "GradientBoosting regression model with OpenAI-powered reasoning "
            "and rule-based domain heuristics to produce an explainable "
            "sustainability score (0-100) for any product."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_routes.router)
    app.include_router(scoring_routes.router)
    app.include_router(train_routes.router)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        logger.warning("Validation error: %s", exc.errors())
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "endpoints": ["/health", "/score", "/score/batch", "/train"],
        }

    return app


app = create_app()
