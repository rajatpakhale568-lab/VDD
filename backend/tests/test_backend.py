from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.report import generate_assessment_pdf


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_register_and_login() -> None:
    with TestClient(app) as client:
        email = "pytest-user@example.com"
        registered = client.post("/auth/register", json={"name": "Pytest User", "email": email, "password": "Secret123!"})
        assert registered.status_code in {201, 409}
        login = client.post("/auth/login", json={"email": email, "password": "Secret123!"})
        assert login.status_code == 200
        assert "access_token" in login.json()


def test_pdf_report_generation() -> None:
    pdf = generate_assessment_pdf(
        1,
        {"make": "Maruti", "model": "Swift", "year": 2022},
        [{"damage_type": "dent", "part": "door", "severity": "moderate", "confidence": 0.91}],
        {
            "parts_cost": 5000,
            "labour_cost": 2000,
            "paint_cost": 3000,
            "gst": 1800,
            "total": 11800,
            "total_min": 10400,
            "total_max": 13200,
            "disclaimer": "Estimate only.",
        },
    )
    assert pdf.startswith(b"%PDF")
