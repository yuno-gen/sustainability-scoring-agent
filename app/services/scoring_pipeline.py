"""End-to-end scoring orchestration.

Glues together the LLM reasoning, feature engineering, ML model,
rule-based adjustments and explainability engine into a single callable
:class:`ScoringPipeline` that the API and Streamlit UI both depend on.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from app.logger import get_logger
from app.schemas import (
    LLMReasoning,
    ProductInput,
    ScoreBreakdown,
    ScoreResponse,
)
from app.services.explanation import ExplanationEngine, get_explanation_engine
from app.services.llm_service import LLMService, get_llm_service
from app.services.rules import evaluate_rules
from app.services.scoring_model import ScoringModel, get_scoring_model

logger = get_logger(__name__)


class ScoringPipeline:
    """Composable orchestrator for the scoring workflow."""

    def __init__(
        self,
        scoring_model: Optional[ScoringModel] = None,
        llm_service: Optional[LLMService] = None,
        explanation_engine: Optional[ExplanationEngine] = None,
    ) -> None:
        self.scoring_model = scoring_model or get_scoring_model()
        self.llm_service = llm_service or get_llm_service()
        self.explanation_engine = explanation_engine or get_explanation_engine()

    def score(self, product: ProductInput) -> ScoreResponse:
        """Score a single product and return a populated response model."""

        logger.info("Scoring product '%s'...", product.product_name)

        llm_reasoning: LLMReasoning = self.llm_service.analyse(product)

        model_score, model_confidence = self.scoring_model.predict_with_confidence(
            product, llm_reasoning
        )

        rule_adjustment, rule_effects = evaluate_rules(product, llm_reasoning)
        final_score_float = float(np.clip(model_score + rule_adjustment, 0.0, 100.0))
        final_score = int(round(final_score_float))

        explanation, factors = self.explanation_engine.build(
            product=product,
            llm=llm_reasoning,
            model_score=model_score,
            rule_adjustment=rule_adjustment,
            final_score=final_score_float,
            rule_effects=rule_effects,
        )

        confidence_penalty = 0.05 * len(llm_reasoning.risk_flags)
        adjusted_confidence = float(np.clip(model_confidence - confidence_penalty, 0.05, 0.99))

        breakdown = ScoreBreakdown(
            model_score=round(model_score, 2),
            rule_adjustment=round(rule_adjustment, 2),
            final_score=round(final_score_float, 2),
            contributing_factors=factors,
        )

        response = ScoreResponse(
            product_name=product.product_name,
            sustainability_score=final_score,
            confidence=round(adjusted_confidence, 3),
            explanation=explanation,
            risk_flags=llm_reasoning.risk_flags,
            sustainability_sentiment=llm_reasoning.sustainability_sentiment,
            breakdown=breakdown,
        )
        logger.info(
            "Scored '%s': %d/100 (model=%.2f, rules=%+.2f, confidence=%.2f)",
            product.product_name,
            final_score,
            model_score,
            rule_adjustment,
            adjusted_confidence,
        )
        return response

    def score_batch(self, products: List[ProductInput]) -> List[ScoreResponse]:
        """Score a batch of products."""

        logger.info("Scoring batch of %d product(s).", len(products))
        return [self.score(product) for product in products]


_default_pipeline: Optional[ScoringPipeline] = None


def get_scoring_pipeline() -> ScoringPipeline:
    """Return the process-wide :class:`ScoringPipeline` singleton."""

    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = ScoringPipeline()
    return _default_pipeline


def reset_scoring_pipeline() -> None:
    """Clear the cached pipeline (used after retraining the model)."""

    global _default_pipeline
    _default_pipeline = None


__all__ = ["ScoringPipeline", "get_scoring_pipeline", "reset_scoring_pipeline"]
