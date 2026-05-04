"""Feature engineering pipeline.

Converts a :class:`~app.schemas.ProductInput` plus an optional
:class:`~app.schemas.LLMReasoning` payload into a fixed-length feature
vector suitable for the predictive scoring model. Keeping the feature
contract explicit (see :data:`FEATURE_NAMES`) guarantees that training
and inference always agree on the column ordering.

The pipeline is intentionally implemented with deterministic, dependency
free transforms (no fitted scaler) so it can be safely reused for both
synthetic-data training and real-time inference without persisting an
extra preprocessor object.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np

from app.logger import get_logger
from app.schemas import LLMReasoning, ProductInput

logger = get_logger(__name__)


SUSTAINABLE_MATERIALS: tuple[str, ...] = (
    "recycled",
    "recycled plastic",
    "recycled aluminum",
    "recycled aluminium",
    "recycled steel",
    "organic cotton",
    "bamboo",
    "hemp",
    "cork",
    "bioplastic",
    "biodegradable",
    "linen",
    "wool",
    "wood",
    "paper",
    "cardboard",
)

UNSUSTAINABLE_MATERIALS: tuple[str, ...] = (
    "virgin plastic",
    "pvc",
    "polyester",
    "nylon",
    "lead",
    "mercury",
    "cadmium",
    "asbestos",
    "styrofoam",
    "polystyrene",
)

POSITIVE_KEYWORDS: tuple[str, ...] = (
    "renewable",
    "recyclable",
    "biodegradable",
    "compostable",
    "low-carbon",
    "low carbon",
    "carbon neutral",
    "carbon-neutral",
    "fair trade",
    "fair-trade",
    "ethical",
    "circular",
    "reuse",
    "reusable",
    "energy efficient",
    "energy-efficient",
    "solar",
    "wind power",
    "iso 14001",
    "certified",
)

NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "hazardous",
    "toxic",
    "single-use",
    "single use",
    "non-recyclable",
    "non recyclable",
    "fossil",
    "diesel",
    "child labor",
    "child labour",
    "deforestation",
    "pollution",
    "landfill",
    "leak",
    "spill",
    "violation",
    "non-compliant",
    "non compliant",
)

SENTIMENT_MAP: dict[str, float] = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}


FEATURE_NAMES: tuple[str, ...] = (
    "carbon_footprint",
    "carbon_footprint_log",
    "recyclability_rate",
    "n_materials",
    "share_sustainable_materials",
    "share_unsustainable_materials",
    "process_n_words",
    "process_positive_kw",
    "process_negative_kw",
    "notes_n_words",
    "notes_positive_kw",
    "notes_negative_kw",
    "llm_n_risk_flags",
    "llm_sentiment",
    "llm_n_keywords",
)


@dataclass(frozen=True)
class FeatureVector:
    """A fixed-length feature vector with named columns."""

    values: np.ndarray
    names: Sequence[str] = FEATURE_NAMES

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in zip(self.names, self.values)}


def _count_keyword_hits(text: str, keywords: Iterable[str]) -> int:
    """Return the total number of keyword occurrences in ``text``."""

    if not text:
        return 0
    lowered = text.lower()
    return sum(lowered.count(keyword) for keyword in keywords)


def _share_of_materials(materials: Sequence[str], reference: Iterable[str]) -> float:
    """Return the share (0-1) of ``materials`` that match ``reference`` tokens."""

    if not materials:
        return 0.0
    ref = tuple(reference)
    hits = 0
    for material in materials:
        token = material.lower()
        if any(keyword in token for keyword in ref):
            hits += 1
    return hits / len(materials)


def _word_count(text: str) -> int:
    if not text:
        return 0
    return len(re.findall(r"\b\w+\b", text))


def extract_text_signals(text: str) -> dict[str, int]:
    """Return positive/negative keyword counts for a piece of text."""

    return {
        "positive": _count_keyword_hits(text, POSITIVE_KEYWORDS),
        "negative": _count_keyword_hits(text, NEGATIVE_KEYWORDS),
        "n_words": _word_count(text),
    }


def detected_keywords(text: str) -> List[str]:
    """Return the set of sustainability keywords detected in ``text``."""

    if not text:
        return []
    lowered = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for keyword in (*POSITIVE_KEYWORDS, *NEGATIVE_KEYWORDS):
        if keyword in lowered and keyword not in seen:
            found.append(keyword)
            seen.add(keyword)
    return found


def build_feature_vector(
    product: ProductInput,
    llm: LLMReasoning | None = None,
) -> FeatureVector:
    """Convert a product (and optional LLM output) into a feature vector."""

    llm = llm or LLMReasoning()

    process_signals = extract_text_signals(product.manufacturing_process)
    notes_signals = extract_text_signals(product.supply_chain_notes)

    share_sustainable = _share_of_materials(product.materials, SUSTAINABLE_MATERIALS)
    share_unsustainable = _share_of_materials(product.materials, UNSUSTAINABLE_MATERIALS)

    values = np.array(
        [
            float(product.carbon_footprint),
            float(np.log1p(product.carbon_footprint)),
            float(product.recyclability_rate),
            float(len(product.materials)),
            float(share_sustainable),
            float(share_unsustainable),
            float(process_signals["n_words"]),
            float(process_signals["positive"]),
            float(process_signals["negative"]),
            float(notes_signals["n_words"]),
            float(notes_signals["positive"]),
            float(notes_signals["negative"]),
            float(len(llm.risk_flags)),
            float(SENTIMENT_MAP.get(llm.sustainability_sentiment, 0.0)),
            float(len(llm.detected_keywords)),
        ],
        dtype=np.float64,
    )

    if values.shape[0] != len(FEATURE_NAMES):
        raise RuntimeError(
            f"Feature vector size mismatch: got {values.shape[0]} expected {len(FEATURE_NAMES)}"
        )

    logger.debug(
        "Built feature vector for '%s': %s",
        product.product_name,
        {name: float(value) for name, value in zip(FEATURE_NAMES, values)},
    )
    return FeatureVector(values=values)


def build_feature_matrix(
    products: Sequence[ProductInput],
    llm_outputs: Sequence[LLMReasoning] | None = None,
) -> np.ndarray:
    """Vectorise a sequence of products into a 2D feature matrix."""

    if llm_outputs is None:
        llm_outputs = [LLMReasoning() for _ in products]
    if len(llm_outputs) != len(products):
        raise ValueError("products and llm_outputs must have the same length")

    rows = [
        build_feature_vector(product, llm).values
        for product, llm in zip(products, llm_outputs)
    ]
    return np.vstack(rows)
