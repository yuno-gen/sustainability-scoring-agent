"""Schema validation tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import ProductInput


def test_product_input_normalises_materials() -> None:
    product = ProductInput(
        product_name="Test",
        materials=["  Recycled Plastic  ", "Bamboo"],
        manufacturing_process="Renewable energy production line.",
        carbon_footprint=1.0,
        recyclability_rate=80.0,
        supply_chain_notes="Fair-trade certified suppliers.",
    )
    assert product.materials == ["recycled plastic", "bamboo"]


def test_product_input_rejects_empty_materials() -> None:
    with pytest.raises(ValidationError):
        ProductInput(
            product_name="Test",
            materials=[],
            manufacturing_process="Renewable energy.",
            carbon_footprint=1.0,
            recyclability_rate=80.0,
            supply_chain_notes="Notes here.",
        )


def test_product_input_rejects_out_of_range_recyclability() -> None:
    with pytest.raises(ValidationError):
        ProductInput(
            product_name="Test",
            materials=["bamboo"],
            manufacturing_process="Renewable energy.",
            carbon_footprint=1.0,
            recyclability_rate=120.0,
            supply_chain_notes="Notes here.",
        )
