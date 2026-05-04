"""LLM-based reasoning service.

If an OpenAI API key is configured (``OPENAI_API_KEY``), the service uses
the official ``openai`` Python SDK to obtain a structured JSON analysis of
the unstructured ``supply_chain_notes`` and ``manufacturing_process`` text
fields.

When no API key is available - or any error occurs while calling the
remote API - the module falls back to a fully deterministic, dependency
free heuristic so that the rest of the pipeline always remains
operational. This keeps the project demo-ready in offline environments
and during automated tests.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from app.config import Settings, get_settings
from app.logger import get_logger
from app.schemas import LLMReasoning, ProductInput
from app.services.feature_engineering import (
    NEGATIVE_KEYWORDS,
    POSITIVE_KEYWORDS,
    detected_keywords,
    extract_text_signals,
)

logger = get_logger(__name__)


SYSTEM_PROMPT = (
    "You are a sustainability analyst. Read the supplied product information "
    "and return a STRICT JSON object with the keys: \n"
    "  - risk_flags: array of short strings describing sustainability or "
    "circularity risks you can detect from the text.\n"
    "  - sustainability_sentiment: one of 'positive', 'neutral', 'negative'.\n"
    "  - explanation: 1-3 sentence justification.\n"
    "  - detected_keywords: array of relevant sustainability-related "
    "keywords found in the text.\n"
    "Return ONLY the JSON object, no markdown, no commentary."
)


def _build_user_prompt(product: ProductInput) -> str:
    """Format the user-side prompt sent to the LLM."""

    return (
        f"Product name: {product.product_name}\n"
        f"Materials: {', '.join(product.materials)}\n"
        f"Manufacturing process: {product.manufacturing_process}\n"
        f"Carbon footprint (kg CO2e): {product.carbon_footprint}\n"
        f"Recyclability rate (%): {product.recyclability_rate}\n"
        f"Supply chain notes: {product.supply_chain_notes}\n"
    )


class LLMService:
    """Wrapper around the LLM call with a deterministic offline fallback."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client: Any | None = None
        if self.settings.llm_enabled:
            try:
                from openai import OpenAI  # imported lazily to avoid hard dep

                self._client = OpenAI(
                    api_key=self.settings.openai_api_key,
                    timeout=self.settings.openai_request_timeout,
                )
                logger.info("OpenAI client initialised (model=%s)", self.settings.openai_model)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falling back to heuristic LLM: %s", exc)
                self._client = None

    @property
    def is_live(self) -> bool:
        """Return ``True`` if a real OpenAI client is wired up."""

        return self._client is not None

    def analyse(self, product: ProductInput) -> LLMReasoning:
        """Return structured reasoning for ``product``."""

        if self._client is not None:
            try:
                return self._analyse_via_openai(product)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "OpenAI call failed (%s); falling back to heuristic LLM.", exc
                )

        return self._analyse_via_heuristic(product)

    def _analyse_via_openai(self, product: ProductInput) -> LLMReasoning:
        """Call the OpenAI Chat Completions API and parse the response."""

        assert self._client is not None  # for type checkers

        completion = self._client.chat.completions.create(
            model=self.settings.openai_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(product)},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw = completion.choices[0].message.content or "{}"
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("LLM returned non-JSON payload (%s); using heuristic.", exc)
            return self._analyse_via_heuristic(product)

        reasoning = LLMReasoning.model_validate(
            {
                "risk_flags": payload.get("risk_flags", []) or [],
                "sustainability_sentiment": payload.get(
                    "sustainability_sentiment", "neutral"
                ),
                "explanation": payload.get("explanation", "") or "",
                "detected_keywords": payload.get("detected_keywords", []) or [],
            }
        )
        logger.info(
            "LLM returned %d risk flags / sentiment=%s for product=%s",
            len(reasoning.risk_flags),
            reasoning.sustainability_sentiment,
            product.product_name,
        )
        return reasoning

    def _analyse_via_heuristic(self, product: ProductInput) -> LLMReasoning:
        """Deterministic offline fallback that mimics the LLM contract."""

        combined_text = f"{product.manufacturing_process}\n{product.supply_chain_notes}"
        signals = extract_text_signals(combined_text)
        keywords = detected_keywords(combined_text)

        risk_flags: list[str] = []
        lowered = combined_text.lower()
        for negative in NEGATIVE_KEYWORDS:
            if negative in lowered and negative not in risk_flags:
                risk_flags.append(f"contains '{negative}'")
        if product.carbon_footprint > 50:
            risk_flags.append("very high carbon footprint")
        elif product.carbon_footprint > 20:
            risk_flags.append("elevated carbon footprint")
        if product.recyclability_rate < 30:
            risk_flags.append("low recyclability rate")

        positive_hits = signals["positive"]
        negative_hits = signals["negative"]
        if negative_hits >= max(positive_hits + 1, 2) or risk_flags:
            sentiment = "negative"
        elif positive_hits >= negative_hits + 2:
            sentiment = "positive"
        elif positive_hits == 0 and negative_hits == 0:
            sentiment = "neutral"
        else:
            sentiment = "neutral"

        explanation_parts: list[str] = []
        if positive_hits:
            explanation_parts.append(
                f"detected {positive_hits} positive sustainability signal(s)"
            )
        if negative_hits:
            explanation_parts.append(
                f"detected {negative_hits} concerning signal(s)"
            )
        if product.carbon_footprint:
            explanation_parts.append(
                f"carbon footprint at {product.carbon_footprint:.1f} kg CO2e/unit"
            )
        if product.recyclability_rate is not None:
            explanation_parts.append(
                f"recyclability at {product.recyclability_rate:.0f}%"
            )

        explanation = (
            "Heuristic analysis: " + "; ".join(explanation_parts) + "."
            if explanation_parts
            else "Heuristic analysis: no strong signals detected."
        )

        reasoning = LLMReasoning(
            risk_flags=risk_flags,
            sustainability_sentiment=sentiment,  # type: ignore[arg-type]
            explanation=explanation,
            detected_keywords=keywords,
        )
        logger.info(
            "Heuristic LLM produced sentiment=%s with %d risk flags for product=%s",
            sentiment,
            len(risk_flags),
            product.product_name,
        )
        return reasoning


_default_service: LLMService | None = None


def get_llm_service() -> LLMService:
    """Return a process-wide LLM service singleton."""

    global _default_service
    if _default_service is None:
        _default_service = LLMService()
    return _default_service


__all__ = ["LLMService", "get_llm_service", "POSITIVE_KEYWORDS", "NEGATIVE_KEYWORDS"]
