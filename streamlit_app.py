"""Streamlit demo UI for the Sustainability Scoring Agent.

Runs the full pipeline locally without requiring the FastAPI server.
Launch with::

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
from typing import List

import pandas as pd
import streamlit as st

from app.logger import get_logger
from app.schemas import ProductInput
from app.services.scoring_pipeline import get_scoring_pipeline

logger = get_logger(__name__)


st.set_page_config(
    page_title="AI-Driven Sustainability Scoring Agent",
    page_icon=None,
    layout="wide",
)


@st.cache_resource(show_spinner="Loading scoring pipeline (training model on first run)...")
def load_pipeline():
    return get_scoring_pipeline()


def _score_to_label(score: int) -> str:
    if score >= 80:
        return "Excellent"
    if score >= 65:
        return "Strong"
    if score >= 50:
        return "Moderate"
    if score >= 35:
        return "At Risk"
    return "Poor"


def _render_single_result(result) -> None:
    score = result.sustainability_score
    label = _score_to_label(score)
    cols = st.columns([1, 1, 1, 1])
    cols[0].metric("Sustainability Score", f"{score}/100", label)
    cols[1].metric("Confidence", f"{result.confidence*100:.0f}%")
    cols[2].metric("Risk Flags", str(len(result.risk_flags)))
    cols[3].metric("Sentiment", result.sustainability_sentiment.title())

    st.progress(min(max(score, 0), 100) / 100.0)

    st.subheader("Explanation")
    st.write(result.explanation)

    if result.risk_flags:
        st.subheader("Risk Flags")
        for flag in result.risk_flags:
            st.markdown(f"- {flag}")

    with st.expander("Score breakdown", expanded=False):
        breakdown = result.breakdown
        st.write(
            {
                "model_score": breakdown.model_score,
                "rule_adjustment": breakdown.rule_adjustment,
                "final_score": breakdown.final_score,
            }
        )
        st.markdown("**Contributing factors**")
        for factor in breakdown.contributing_factors:
            st.markdown(f"- {factor}")


def _single_product_view(pipeline) -> None:
    st.markdown("Provide product details below and click **Score product**.")

    default_payload = {
        "product_name": "EcoBottle 500ml",
        "materials": ["recycled plastic", "bamboo"],
        "manufacturing_process": (
            "Manufactured using renewable energy and a closed-loop water "
            "recycling system. ISO 14001 certified facility."
        ),
        "carbon_footprint": 3.5,
        "recyclability_rate": 92.0,
        "supply_chain_notes": (
            "All suppliers are fair-trade certified. Logistics use carbon-neutral "
            "shipping and biodegradable packaging."
        ),
    }

    with st.form("product_form"):
        product_name = st.text_input("Product name", default_payload["product_name"])
        materials_raw = st.text_input(
            "Materials (comma separated)",
            ", ".join(default_payload["materials"]),
        )
        manufacturing_process = st.text_area(
            "Manufacturing process", default_payload["manufacturing_process"], height=100
        )
        cols = st.columns(2)
        carbon_footprint = cols[0].number_input(
            "Carbon footprint (kg CO2e per unit)",
            min_value=0.0,
            max_value=1000.0,
            value=float(default_payload["carbon_footprint"]),
            step=0.5,
        )
        recyclability_rate = cols[1].number_input(
            "Recyclability rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(default_payload["recyclability_rate"]),
            step=1.0,
        )
        supply_chain_notes = st.text_area(
            "Supply chain notes", default_payload["supply_chain_notes"], height=120
        )
        submitted = st.form_submit_button("Score product", type="primary")

    if not submitted:
        return

    materials = [m.strip() for m in materials_raw.split(",") if m.strip()]
    if not materials:
        st.error("Please provide at least one material.")
        return

    try:
        product = ProductInput(
            product_name=product_name,
            materials=materials,
            manufacturing_process=manufacturing_process,
            carbon_footprint=carbon_footprint,
            recyclability_rate=recyclability_rate,
            supply_chain_notes=supply_chain_notes,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Invalid input: {exc}")
        return

    with st.spinner("Scoring product..."):
        result = pipeline.score(product)
    _render_single_result(result)


def _batch_view(pipeline) -> None:
    st.markdown(
        "Upload a JSON file with a `products` array (matching the `/score/batch` "
        "schema) or paste JSON directly."
    )

    uploaded = st.file_uploader("Upload JSON", type=["json"])
    pasted = st.text_area("...or paste JSON here", height=180, placeholder='{"products": [...]}')

    raw: str | None = None
    if uploaded is not None:
        raw = uploaded.read().decode("utf-8")
    elif pasted.strip():
        raw = pasted

    if not raw:
        return

    try:
        payload = json.loads(raw)
        items = payload.get("products") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise ValueError("Expected an object with a 'products' list or a JSON list.")
        products: List[ProductInput] = [ProductInput.model_validate(item) for item in items]
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not parse input: {exc}")
        return

    with st.spinner(f"Scoring {len(products)} product(s)..."):
        results = pipeline.score_batch(products)

    df = pd.DataFrame(
        [
            {
                "product_name": r.product_name,
                "score": r.sustainability_score,
                "label": _score_to_label(r.sustainability_score),
                "confidence": round(r.confidence, 3),
                "sentiment": r.sustainability_sentiment,
                "risk_flags": "; ".join(r.risk_flags),
            }
            for r in results
        ]
    )
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download results as CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="sustainability_scores.csv",
        mime="text/csv",
    )

    with st.expander("Per-product detail", expanded=False):
        for result in results:
            st.markdown(f"### {result.product_name}")
            _render_single_result(result)
            st.divider()


def main() -> None:
    st.title("AI-Driven Sustainability Scoring Agent")
    st.caption(
        "Combines XGBoost / GradientBoosting regression with LLM reasoning "
        "and rule-based heuristics to produce an explainable 0-100 score."
    )

    pipeline = load_pipeline()

    tab_single, tab_batch = st.tabs(["Single product", "Batch scoring"])
    with tab_single:
        _single_product_view(pipeline)
    with tab_batch:
        _batch_view(pipeline)

    with st.sidebar:
        st.header("About")
        st.write(
            "This portfolio project demonstrates how a Product Analyst / AI "
            "Engineer can fuse structured supply-chain data with unstructured "
            "text via LLMs to produce explainable sustainability scoring."
        )
        st.write(
            "Set the `OPENAI_API_KEY` environment variable to enable real "
            "LLM-powered reasoning. Without it, the system uses a built-in "
            "deterministic heuristic so the demo always works."
        )


if __name__ == "__main__":
    main()
