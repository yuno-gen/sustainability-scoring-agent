"""FastAPI endpoint smoke tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_health_endpoint() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert "version" in body


def test_score_endpoint_returns_valid_payload() -> None:
    client = TestClient(create_app())
    payload = {
        "product_name": "EcoBottle",
        "materials": ["recycled plastic", "bamboo"],
        "manufacturing_process": "Renewable solar energy with closed-loop water recycling.",
        "carbon_footprint": 3.0,
        "recyclability_rate": 90.0,
        "supply_chain_notes": "Fair-trade certified suppliers; carbon-neutral logistics.",
    }
    response = client.post("/score", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0 <= body["sustainability_score"] <= 100
    assert 0 <= body["confidence"] <= 1
    assert isinstance(body["risk_flags"], list)
    assert body["explanation"]


def test_batch_endpoint() -> None:
    client = TestClient(create_app())
    payload = {
        "products": [
            {
                "product_name": "EcoBottle",
                "materials": ["recycled plastic"],
                "manufacturing_process": "Renewable solar energy.",
                "carbon_footprint": 2.0,
                "recyclability_rate": 95.0,
                "supply_chain_notes": "Fair-trade certified suppliers.",
            },
            {
                "product_name": "Polluter",
                "materials": ["virgin plastic", "pvc"],
                "manufacturing_process": "Diesel-powered manufacturing with hazardous solvents.",
                "carbon_footprint": 60.0,
                "recyclability_rate": 10.0,
                "supply_chain_notes": "Pollution incidents reported; non-compliant suppliers.",
            },
        ]
    }
    response = client.post("/score/batch", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["results"]) == 2
    assert body["results"][0]["sustainability_score"] >= body["results"][1]["sustainability_score"]
