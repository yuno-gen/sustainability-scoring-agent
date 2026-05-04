"""Synthetic dataset generator.

Builds a labelled dataset of plausible product descriptions paired with a
sustainability score in [0, 100]. The generator deliberately injects a
known signal-to-noise structure so the regression model can learn
meaningful relationships between features and the target.

The output is shaped so it can be passed straight through the same
:mod:`app.services.feature_engineering` pipeline that runs at inference
time, ensuring train-serve consistency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from app.logger import get_logger
from app.schemas import LLMReasoning, ProductInput
from app.services.feature_engineering import (
    SUSTAINABLE_MATERIALS,
    UNSUSTAINABLE_MATERIALS,
    build_feature_matrix,
)

logger = get_logger(__name__)


PROCESS_TEMPLATES_POSITIVE: tuple[str, ...] = (
    "Manufactured in a facility powered by renewable solar and wind energy with closed-loop water recycling.",
    "Assembled using energy-efficient machinery and certified ISO 14001 environmental management systems.",
    "Produced with low-carbon electricity and reusable packaging across all sites.",
    "Crafted by fair-trade certified suppliers with biodegradable inputs and minimal waste.",
    "Built on a circular production line that reuses scrap material and recovers heat.",
)

PROCESS_TEMPLATES_NEUTRAL: tuple[str, ...] = (
    "Standard injection moulding process with conventional grid electricity.",
    "Assembled in a regional facility using a mix of renewable and fossil energy.",
    "Conventional manufacturing line with periodic environmental reporting.",
    "Multi-stage assembly using both recycled and virgin inputs.",
)

PROCESS_TEMPLATES_NEGATIVE: tuple[str, ...] = (
    "Manufactured using diesel generators and single-use plastic packaging.",
    "Assembled in facilities with reported pollution incidents and weak compliance.",
    "Production relies on hazardous solvents and fossil-fuel powered logistics.",
    "Energy-intensive smelting process with non-recyclable by-products.",
)

NOTES_POSITIVE: tuple[str, ...] = (
    "Suppliers are fair-trade certified and ship via low-carbon sea freight.",
    "Reusable take-back program in place; over 80% of materials are recyclable.",
    "Carbon-neutral logistics partner; renewable energy used throughout warehousing.",
    "ISO 14001 certified suppliers with biodegradable packaging across the chain.",
)

NOTES_NEUTRAL: tuple[str, ...] = (
    "Mixed supplier base across three continents with standard logistics.",
    "Some suppliers report sustainability metrics, others do not.",
    "Distribution by air and sea; partial recyclable packaging.",
)

NOTES_NEGATIVE: tuple[str, ...] = (
    "Several suppliers flagged for non-compliance and pollution incidents.",
    "Logistics rely on diesel trucking; single-use plastic wrapping reported.",
    "Hazardous waste handling violations were reported in the last audit.",
    "Suppliers linked to deforestation and child-labor concerns.",
)

PRODUCT_BASES: tuple[str, ...] = (
    "Bottle", "Chair", "Phone Case", "T-Shirt", "Backpack", "Notebook",
    "Sneaker", "Headphones", "Lamp", "Charger", "Toothbrush", "Mug",
    "Jacket", "Toy", "Speaker",
)


@dataclass(frozen=True)
class SyntheticBatch:
    """Container holding generated products and their target scores."""

    products: List[ProductInput]
    llm_outputs: List[LLMReasoning]
    scores: np.ndarray


def _sample_materials(rng: np.random.Generator, profile: str) -> List[str]:
    if profile == "positive":
        pool = SUSTAINABLE_MATERIALS
        n = int(rng.integers(2, 5))
        return list(rng.choice(pool, size=n, replace=False))
    if profile == "negative":
        bad_pool = UNSUSTAINABLE_MATERIALS
        n_bad = int(rng.integers(1, 3))
        materials = list(rng.choice(bad_pool, size=n_bad, replace=False))
        if rng.random() < 0.5:
            materials.append(str(rng.choice(SUSTAINABLE_MATERIALS)))
        return materials
    # neutral - blend
    pool = SUSTAINABLE_MATERIALS + UNSUSTAINABLE_MATERIALS
    n = int(rng.integers(2, 5))
    return list(rng.choice(pool, size=n, replace=False))


def _sample_text(rng: np.random.Generator, profile: str, kind: str) -> str:
    mapping = {
        ("process", "positive"): PROCESS_TEMPLATES_POSITIVE,
        ("process", "neutral"): PROCESS_TEMPLATES_NEUTRAL,
        ("process", "negative"): PROCESS_TEMPLATES_NEGATIVE,
        ("notes", "positive"): NOTES_POSITIVE,
        ("notes", "neutral"): NOTES_NEUTRAL,
        ("notes", "negative"): NOTES_NEGATIVE,
    }
    return str(rng.choice(mapping[(kind, profile)]))


def _profile_distribution(rng: np.random.Generator) -> str:
    return str(rng.choice(["positive", "neutral", "negative"], p=[0.4, 0.3, 0.3]))


def _sample_carbon(rng: np.random.Generator, profile: str) -> float:
    if profile == "positive":
        return float(np.clip(rng.normal(loc=4.0, scale=2.5), 0.1, 200.0))
    if profile == "negative":
        return float(np.clip(rng.normal(loc=45.0, scale=20.0), 5.0, 500.0))
    return float(np.clip(rng.normal(loc=15.0, scale=8.0), 0.5, 200.0))


def _sample_recyclability(rng: np.random.Generator, profile: str) -> float:
    if profile == "positive":
        return float(np.clip(rng.normal(loc=85.0, scale=10.0), 0.0, 100.0))
    if profile == "negative":
        return float(np.clip(rng.normal(loc=20.0, scale=12.0), 0.0, 100.0))
    return float(np.clip(rng.normal(loc=55.0, scale=15.0), 0.0, 100.0))


def _llm_reasoning_for(profile: str, process: str, notes: str) -> LLMReasoning:
    """Build a deterministic LLM-style reasoning object used during training."""

    combined = f"{process} {notes}".lower()
    risk_flags: list[str] = []
    if profile == "negative":
        risk_flags.append("non-compliant supplier")
        if "hazardous" in combined or "pollution" in combined:
            risk_flags.append("hazardous materials reported")
        if "diesel" in combined or "fossil" in combined:
            risk_flags.append("fossil-fuel intensive logistics")
    elif profile == "neutral" and ("single-use" in combined or "non-recyclable" in combined):
        risk_flags.append("partial non-recyclable packaging")

    sentiment_map = {"positive": "positive", "neutral": "neutral", "negative": "negative"}
    detected = []
    for kw in (
        "renewable", "recyclable", "carbon-neutral", "fair-trade", "iso 14001",
        "hazardous", "single-use", "non-recyclable", "diesel", "pollution",
    ):
        if kw in combined:
            detected.append(kw)

    return LLMReasoning(
        risk_flags=risk_flags,
        sustainability_sentiment=sentiment_map[profile],  # type: ignore[arg-type]
        explanation=f"Synthetic profile: {profile}.",
        detected_keywords=detected,
    )


def _score_from_features(
    carbon: float,
    recyclability: float,
    profile: str,
    n_risk_flags: int,
    sustainable_share: float,
    unsustainable_share: float,
    rng: np.random.Generator,
) -> float:
    """Deterministic ground-truth score with light noise.

    The closed-form mapping below encodes the domain knowledge we expect
    the model to learn:

    * lower carbon footprint -> higher score
    * higher recyclability -> higher score
    * sustainable materials -> bonus
    * unsustainable materials -> penalty
    * each LLM-flagged risk -> penalty
    * profile sentiment -> small bias term
    """

    base = 60.0
    base -= 0.45 * min(carbon, 100.0)
    base += 0.30 * recyclability
    base += 12.0 * sustainable_share
    base -= 18.0 * unsustainable_share
    base -= 5.0 * n_risk_flags
    base += {"positive": 4.0, "neutral": 0.0, "negative": -4.0}[profile]
    base += float(rng.normal(0.0, 3.0))
    return float(np.clip(base, 0.0, 100.0))


def generate_dataset(
    n_samples: int = 2000,
    random_state: int = 42,
) -> SyntheticBatch:
    """Generate ``n_samples`` synthetic products with target scores."""

    rng = np.random.default_rng(random_state)
    products: list[ProductInput] = []
    llm_outputs: list[LLMReasoning] = []
    scores: list[float] = []

    for i in range(n_samples):
        profile = _profile_distribution(rng)
        materials = _sample_materials(rng, profile)
        process = _sample_text(rng, profile, "process")
        notes = _sample_text(rng, profile, "notes")
        carbon = _sample_carbon(rng, profile)
        recyclability = _sample_recyclability(rng, profile)

        product = ProductInput(
            product_name=f"{rng.choice(PRODUCT_BASES)}-{i:05d}",
            materials=materials,
            manufacturing_process=process,
            carbon_footprint=round(carbon, 3),
            recyclability_rate=round(recyclability, 2),
            supply_chain_notes=notes,
        )
        llm = _llm_reasoning_for(profile, process, notes)

        sustainable_share = sum(
            1
            for material in product.materials
            if any(token in material for token in SUSTAINABLE_MATERIALS)
        ) / max(1, len(product.materials))
        unsustainable_share = sum(
            1
            for material in product.materials
            if any(token in material for token in UNSUSTAINABLE_MATERIALS)
        ) / max(1, len(product.materials))

        score = _score_from_features(
            carbon=carbon,
            recyclability=recyclability,
            profile=profile,
            n_risk_flags=len(llm.risk_flags),
            sustainable_share=sustainable_share,
            unsustainable_share=unsustainable_share,
            rng=rng,
        )

        products.append(product)
        llm_outputs.append(llm)
        scores.append(score)

    logger.info(
        "Generated synthetic dataset (n=%d, score_mean=%.2f, score_std=%.2f)",
        n_samples,
        float(np.mean(scores)),
        float(np.std(scores)),
    )
    return SyntheticBatch(products=products, llm_outputs=llm_outputs, scores=np.asarray(scores))


def to_dataframe(batch: SyntheticBatch) -> pd.DataFrame:
    """Render a :class:`SyntheticBatch` to a flat DataFrame for inspection."""

    rows = []
    for product, llm, score in zip(batch.products, batch.llm_outputs, batch.scores):
        rows.append(
            {
                "product_name": product.product_name,
                "materials": "|".join(product.materials),
                "manufacturing_process": product.manufacturing_process,
                "carbon_footprint": product.carbon_footprint,
                "recyclability_rate": product.recyclability_rate,
                "supply_chain_notes": product.supply_chain_notes,
                "llm_n_risk_flags": len(llm.risk_flags),
                "llm_sentiment": llm.sustainability_sentiment,
                "llm_n_keywords": len(llm.detected_keywords),
                "sustainability_score": score,
            }
        )
    return pd.DataFrame(rows)


def build_training_matrix(batch: SyntheticBatch) -> Tuple[np.ndarray, np.ndarray]:
    """Return the (X, y) pair ready for model training."""

    X = build_feature_matrix(batch.products, batch.llm_outputs)
    y = batch.scores
    return X, y


__all__ = [
    "SyntheticBatch",
    "generate_dataset",
    "to_dataframe",
    "build_training_matrix",
]
