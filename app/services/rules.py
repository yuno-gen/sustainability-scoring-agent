"""Rule-based scoring layer.

Applies hand-crafted, domain-specific adjustments on top of the raw ML
prediction. Each rule contributes a small additive delta and a short
human-readable rationale that is later surfaced by the explanation
engine. The combined adjustment is clipped to ``rule_max_adjustment``
from :mod:`app.config` to avoid overpowering the ML model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from app.config import get_settings
from app.logger import get_logger
from app.schemas import LLMReasoning, ProductInput
from app.services.feature_engineering import (
    SUSTAINABLE_MATERIALS,
    UNSUSTAINABLE_MATERIALS,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class RuleEffect:
    """A single rule application result."""

    name: str
    delta: float
    rationale: str


def _share(materials: list[str], reference: tuple[str, ...]) -> float:
    if not materials:
        return 0.0
    hits = sum(
        1 for material in materials if any(token in material for token in reference)
    )
    return hits / len(materials)


def evaluate_rules(product: ProductInput, llm: LLMReasoning) -> Tuple[float, List[RuleEffect]]:
    """Return the total clipped rule adjustment and the per-rule effects.

    The returned tuple is ``(clipped_total, effects)`` where ``effects``
    contains every rule that fired (positive or negative). The list is
    used by the explanation engine to surface the rationale to end
    users.
    """

    settings = get_settings()
    effects: list[RuleEffect] = []

    if product.carbon_footprint >= 50:
        effects.append(
            RuleEffect(
                name="very_high_carbon_penalty",
                delta=-10.0,
                rationale=f"Very high carbon footprint ({product.carbon_footprint:.1f} kg CO2e) heavily penalised.",
            )
        )
    elif product.carbon_footprint >= settings.rule_carbon_penalty_threshold:
        effects.append(
            RuleEffect(
                name="high_carbon_penalty",
                delta=-5.0,
                rationale=f"Carbon footprint ({product.carbon_footprint:.1f} kg CO2e) above sustainable threshold.",
            )
        )
    elif product.carbon_footprint <= 2.0:
        effects.append(
            RuleEffect(
                name="low_carbon_bonus",
                delta=+3.0,
                rationale=f"Excellent low carbon footprint ({product.carbon_footprint:.1f} kg CO2e).",
            )
        )

    if product.recyclability_rate >= 90:
        effects.append(
            RuleEffect(
                name="excellent_recyclability_bonus",
                delta=+6.0,
                rationale=f"Outstanding recyclability rate ({product.recyclability_rate:.0f}%).",
            )
        )
    elif product.recyclability_rate >= settings.rule_recyclability_bonus_threshold:
        effects.append(
            RuleEffect(
                name="recyclability_bonus",
                delta=+3.0,
                rationale=f"High recyclability rate ({product.recyclability_rate:.0f}%).",
            )
        )
    elif product.recyclability_rate < 25:
        effects.append(
            RuleEffect(
                name="low_recyclability_penalty",
                delta=-5.0,
                rationale=f"Low recyclability rate ({product.recyclability_rate:.0f}%).",
            )
        )

    sustainable_share = _share(product.materials, SUSTAINABLE_MATERIALS)
    unsustainable_share = _share(product.materials, UNSUSTAINABLE_MATERIALS)
    if sustainable_share >= 0.5:
        effects.append(
            RuleEffect(
                name="sustainable_materials_bonus",
                delta=+4.0,
                rationale=f"{sustainable_share*100:.0f}% of materials come from sustainable sources.",
            )
        )
    if unsustainable_share >= 0.5:
        effects.append(
            RuleEffect(
                name="unsustainable_materials_penalty",
                delta=-6.0,
                rationale=f"{unsustainable_share*100:.0f}% of materials are flagged as unsustainable.",
            )
        )

    n_risks = len(llm.risk_flags)
    if n_risks:
        delta = -min(2.0 * n_risks, 8.0)
        effects.append(
            RuleEffect(
                name="llm_risk_penalty",
                delta=delta,
                rationale=f"{n_risks} risk flag(s) detected by the LLM reasoning module.",
            )
        )

    if llm.sustainability_sentiment == "positive":
        effects.append(
            RuleEffect(
                name="positive_sentiment_bonus",
                delta=+2.0,
                rationale="LLM reasoning reports overall positive sustainability sentiment.",
            )
        )
    elif llm.sustainability_sentiment == "negative":
        effects.append(
            RuleEffect(
                name="negative_sentiment_penalty",
                delta=-2.0,
                rationale="LLM reasoning reports overall negative sustainability sentiment.",
            )
        )

    raw_total = sum(effect.delta for effect in effects)
    cap = settings.rule_max_adjustment
    clipped_total = max(-cap, min(cap, raw_total))

    if effects:
        logger.info(
            "Rules evaluated for '%s': %d effect(s), raw=%.2f clipped=%.2f",
            product.product_name,
            len(effects),
            raw_total,
            clipped_total,
        )
    return clipped_total, effects


__all__ = ["RuleEffect", "evaluate_rules"]
