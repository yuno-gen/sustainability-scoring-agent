"""End-to-end scoring pipeline tests."""

from __future__ import annotations

from app.schemas import ProductInput
from app.services.scoring_pipeline import ScoringPipeline


def test_green_product_scores_higher_than_dirty(
    pipeline: ScoringPipeline,
    green_product: ProductInput,
    dirty_product: ProductInput,
) -> None:
    green = pipeline.score(green_product)
    dirty = pipeline.score(dirty_product)

    assert 0 <= green.sustainability_score <= 100
    assert 0 <= dirty.sustainability_score <= 100
    assert green.sustainability_score > dirty.sustainability_score
    assert green.sustainability_sentiment in {"positive", "neutral"}
    assert dirty.sustainability_sentiment in {"negative", "neutral"}
    assert dirty.risk_flags  # heuristic LLM should detect at least one risk
    assert green.explanation
    assert dirty.explanation


def test_score_response_breakdown_is_consistent(
    pipeline: ScoringPipeline,
    green_product: ProductInput,
) -> None:
    response = pipeline.score(green_product)
    breakdown = response.breakdown
    assert 0 <= breakdown.final_score <= 100

    # final_score = clip(model_score + rule_adjustment, 0, 100). The two
    # sides of the equation can therefore differ when the raw sum
    # saturates the [0, 100] interval, so we assert either equality
    # (within rounding) or a saturating boundary.
    raw_sum = breakdown.model_score + breakdown.rule_adjustment
    if 0 <= raw_sum <= 100:
        assert abs(raw_sum - breakdown.final_score) <= 1.5
    elif raw_sum > 100:
        assert breakdown.final_score == 100.0
    else:
        assert breakdown.final_score == 0.0

    assert response.confidence > 0
    assert response.confidence <= 1
