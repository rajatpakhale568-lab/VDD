from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.routers.assessments import _split_detections_by_image
from backend.app.services import inference as inference_service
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


def test_fallback_detector_returns_a_detection_and_warning(tmp_path: Path) -> None:
    image_path = tmp_path / "vehicle.jpg"
    image = np.full((200, 300, 3), 180, dtype=np.uint8)
    cv2.rectangle(image, (70, 70), (230, 140), (70, 70, 70), -1)
    cv2.imwrite(str(image_path), image)

    payload = inference_service._fallback_heuristic_detection(image_path)

    assert payload["model_status"] == "fallback"
    assert len(payload["detections"]) == 1
    assert payload["detections"][0]["damage_type"] in {"scratch", "dent"}
    assert payload["detections"][0]["confidence"] == 0.35
    assert payload["detections"][0]["area_ratio"] > 0
    assert "fallback" in payload["warning"].lower()


def test_split_detections_by_image_uses_image_index() -> None:
    grouped = _split_detections_by_image(
        [
            {"damage_type": "dent", "image_index": 1},
            {"damage_type": "scratch", "image_index": 1},
        ],
        image_count=2,
    )
    assert grouped[0] == []
    assert len(grouped[1]) == 2


def test_run_pipeline_preserves_image_index(monkeypatch, tmp_path: Path) -> None:
    img_a = tmp_path / "a.jpg"
    img_b = tmp_path / "b.jpg"
    img_a.write_bytes(b"fake")
    img_b.write_bytes(b"fake")

    def fake_infer(image_path: Path, conf_threshold: float = 0.25) -> dict:
        if image_path == img_b:
            return {
                "detections": [
                    {"damage_type": "dent", "confidence": 0.9, "bbox": [0, 0, 10, 10], "area_ratio": 0.1}
                ]
            }
        return {"detections": []}

    monkeypatch.setattr(inference_service, "infer_image", fake_infer)
    detections, cost = inference_service.run_pipeline(
        image_paths=[img_a, img_b],
        vehicle_info={"make": "maruti", "model": "swift", "year": 2022},
    )
    assert len(detections) == 1
    assert detections[0]["image_index"] == 1
    assert cost["total"] > 0


def test_assessment_upload_report_feedback_and_admin_parts(monkeypatch) -> None:
    def fake_pipeline(image_paths, vehicle_info, city_tier="tier_1", conf_threshold=0.25):
        return (
            [
                {
                    "damage_type": "dent",
                    "part": "door",
                    "severity": "moderate",
                    "confidence": 0.92,
                    "bbox": [10.0, 15.0, 90.0, 85.0],
                    "area_ratio": 0.14,
                    "image_index": 0,
                }
            ],
            {
                "parts_cost": 4000.0,
                "labour_cost": 2000.0,
                "paint_cost": 2500.0,
                "gst": 1530.0,
                "total": 10030.0,
                "total_min": 8800.0,
                "total_max": 11200.0,
                "breakdown": [{"part": "door", "damage_type": "dent", "severity": "moderate", "decision": "repair", "total": 10030.0}],
                "warnings": [],
            },
        )

    monkeypatch.setattr("backend.app.routers.assessments.run_pipeline", fake_pipeline)
    with TestClient(app) as client:
        login = client.post("/auth/login", json={"email": "demo@example.com", "password": "Demo123!"})
        assert login.status_code == 200
        user_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # Tiny valid 1x1 PNG bytes
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
            b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        created = client.post(
            "/assessments",
            headers=user_headers,
            data={"make": "maruti", "model": "swift", "year": "2022", "city_tier": "tier_1"},
            files=[("files", ("car.png", png_bytes, "image/png"))],
        )
        assert created.status_code == 201
        payload = created.json()
        assert payload["images"][0].startswith("/uploads/")
        assert payload["cost"]["decision"] == "repair"
        assert payload["cost"]["pipeline_status"] == "ready"

        detail = client.get(f"/assessments/{payload['id']}", headers=user_headers)
        assert detail.status_code == 200
        assert detail.json()["id"] == payload["id"]

        pdf_resp = client.get(f"/assessments/{payload['id']}/report", headers=user_headers)
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF")

        fb_resp = client.post(
            f"/assessments/{payload['id']}/feedback",
            headers=user_headers,
            data={"accurate": "true", "comment": "Looks accurate"},
        )
        assert fb_resp.status_code == 200
        assert "accurate" in fb_resp.json()["feedback"]

        admin_login = client.post("/auth/login", json={"email": "admin@example.com", "password": "Admin123!"})
        assert admin_login.status_code == 200
        admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

        parts_resp = client.get("/admin/parts", headers=admin_headers)
        assert parts_resp.status_code == 200
        parts = parts_resp.json()
        assert len(parts) > 0
        first_id = parts[0]["id"]

        patch_resp = client.patch(
            f"/admin/parts/{first_id}",
            headers=admin_headers,
            json={"price": 6200.0, "replace_or_repair": "replace"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["price"] == 6200.0
        assert patch_resp.json()["replace_or_repair"] == "replace"
