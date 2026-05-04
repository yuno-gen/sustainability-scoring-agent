"""Explainability engine.

Produces a deterministic, structured explanation of how the final score
was computed and - when an OpenAI client is available - asks the LLM to
rewrite the explanation in fluent natural language. If the LLM call
fails for any reason, the deterministic explanation is returned as-is so
the API contract is never violated.
"""

from __future__ import annotations

from typing import List, Optional

from app.config import Settings, get_settings
from app.logger import get_logger
from app.schemas import LLMReasoning, ProductInput
from app.services.rules import RuleEffect

logger = get_logger(__name__)


REFINEMENT_SYSTEM_PROMPT = (
    "You are a sustainability analyst. Rewrite the supplied bullet-point "
    "score breakdown as a clear, professional paragraph (3-5 sentences). "
    "Preserve every numerical figure and every contributing factor; do not "
    "invent new ones. Speak directly to a Product Analyst audience."
)


def _bullet(label: str, value: str) -> str:
    return f"- {label}: {value}"


def build_deterministic_explanation(
    product: ProductInput,
    llm: LLMReasoning,
    model_score: float,
    rule_adjustment: float,
    final_score: float,
    rule_effects: List[RuleEffect],
) -> tuple[str, List[str]]:
    """Build a deterministic explanation and the list of contributing factors."""

    factors: list[str] = []
    factors.append(f"ML model raw score: {model_score:.1f}/100")
    factors.append(f"Rule-based adjustment: {rule_adjustment:+.1f}")
    factors.append(f"Carbon footprint: {product.carbon_footprint:.1f} kg CO2e")
    factors.append(f"Recyclability: {product.recyclability_rate:.0f}%")
    if product.materials:
        factors.append(f"Materials: {', '.join(product.materials[:5])}")
    factors.append(f"LLM sentiment: {llm.sustainability_sentiment}")
    if llm.risk_flags:
        factors.append("Risk flags: " + "; ".join(llm.risk_flags[:5]))
    for effect in rule_effects:
        factors.append(f"Rule '{effect.name}' ({effect.delta:+.1f}): {effect.rationale}")

    lines = [
        f"Product '{product.product_name}' received a final sustainability score of "
        f"{final_score:.0f}/100.",
        "Score breakdown:",
        _bullet("Model score", f"{model_score:.1f}/100"),
        _bullet("Rule-based adjustment", f"{rule_adjustment:+.1f}"),
        _bullet(
            "Key product signals",
            f"carbon footprint {product.carbon_footprint:.1f} kg CO2e, "
            f"recyclability {product.recyclability_rate:.0f}%, "
            f"{len(product.materials)} material(s)",
        ),
        _bullet("LLM sentiment", llm.sustainability_sentiment),
    ]
    if llm.risk_flags:
        lines.append(_bullet("Detected risks", "; ".join(llm.risk_flags)))
    if rule_effects:
        lines.append("Rule effects:")
        for effect in rule_effects:
            lines.append(_bullet(effect.name, f"{effect.delta:+.1f} - {effect.rationale}"))

    deterministic = "\n".join(lines)
    return deterministic, factors


class ExplanationEngine:
    """Produces final natural-language explanations for the API."""

    def __init__(self, settings: Optional[Settings] = None, llm_client: Optional[object] = None) -> None:
        self.settings = settings or get_settings()
        self._client = llm_client
        if self._client is None and self.settings.llm_enabled:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=self.settings.openai_api_key,
                    timeout=self.settings.openai_request_timeout,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Explanation LLM disabled (%s).", exc)
                self._client = None

    def build(
        self,
        product: ProductInput,
        llm: LLMReasoning,
        model_score: float,
        rule_adjustment: float,
        final_score: float,
        rule_effects: List[RuleEffect],
    ) -> tuple[str, List[str]]:
        """Return ``(explanation_text, contributing_factors)``."""

        deterministic, factors = build_deterministic_explanation(
            product=product,
            llm=llm,
            model_score=model_score,
            rule_adjustment=rule_adjustment,
            final_score=final_score,
            rule_effects=rule_effects,
        )

        if self._client is None:
            return deterministic, factors

        try:
            refined = self._refine_with_llm(deterministic)
            if refined:
                return refined, factors
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to refine explanation via LLM (%s).", exc)
        return deterministic, factors

    def _refine_with_llm(self, deterministic_text: str) -> str:
        """Ask the LLM to rewrite the deterministic explanation."""

        assert self._client is not None
        completion = self._client.chat.completions.create(  # type: ignore[attr-defined]
            model=self.settings.openai_model,
            messages=[
                {"role": "system", "content": REFINEMENT_SYSTEM_PROMPT},
                {"role": "user", "content": deterministic_text},
            ],
            temperature=0.3,
        )
        message = completion.choices[0].message.content or ""
        message = message.strip()
        if not message:
            return ""
        logger.info("LLM refined explanation generated (%d chars).", len(message))
        return message


_default_engine: Optional[ExplanationEngine] = None


def get_explanation_engine() -> ExplanationEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = ExplanationEngine()
    return _default_engine


__all__ = [
    "ExplanationEngine",
    "build_deterministic_explanation",
    "get_explanation_engine",
]
