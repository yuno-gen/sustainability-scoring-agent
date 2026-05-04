"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from app.config import get_settings  # noqa: E402
from app.schemas import ProductInput  # noqa: E402
from app.services.scoring_model import ScoringModel, reset_default_model  # noqa: E402
from app.services.scoring_pipeline import ScoringPipeline, reset_scoring_pipeline  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _persist_session_model() -> ScoringModel:
    """Train a small model once per test session and persist it.

    This keeps the FastAPI startup hook (which loads or trains the model)
    fast across tests by ensuring the on-disk model already exists.
    """

    settings = get_settings()
    model = ScoringModel()
    model.train(n_samples=400, random_state=0)
    model.save(settings.model_path)
    reset_default_model()
    reset_scoring_pipeline()
    return model


@pytest.fixture(scope="session")
def trained_model(_persist_session_model: ScoringModel) -> ScoringModel:
    return _persist_session_model


@pytest.fixture(scope="session")
def pipeline(trained_model: ScoringModel) -> ScoringPipeline:
    return ScoringPipeline(scoring_model=trained_model)


@pytest.fixture()
def green_product() -> ProductInput:
    return ProductInput(
        product_name="EcoBottle 500ml",
        materials=["recycled plastic", "bamboo"],
        manufacturing_process=(
            "Manufactured using renewable solar and wind energy in an "
            "ISO 14001 certified facility with closed-loop water recycling."
        ),
        carbon_footprint=3.5,
        recyclability_rate=92.0,
        supply_chain_notes=(
            "All suppliers are fair-trade certified. Logistics use carbon-neutral "
            "shipping and biodegradable packaging."
        ),
    )


@pytest.fixture()
def dirty_product() -> ProductInput:
    return ProductInput(
        product_name="FastFashion T-Shirt",
        materials=["polyester", "virgin plastic"],
        manufacturing_process=(
            "Conventional dyeing process with diesel-powered logistics and "
            "single-use plastic wrapping."
        ),
        carbon_footprint=42.0,
        recyclability_rate=15.0,
        supply_chain_notes=(
            "Suppliers flagged for non-compliance and pollution incidents. "
            "Logistics rely on diesel trucking and hazardous solvents."
        ),
    )
