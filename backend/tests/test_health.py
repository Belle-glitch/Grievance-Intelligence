"""Verify the API liveness contract and offline documentation."""

from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_swagger_uses_local_assets_and_describes_health() -> None:
    with TestClient(app) as client:
        docs = client.get("/docs")
        assert docs.status_code == 200
        assert "Swagger UI" in docs.text
        for asset in ["swagger-ui.css", "swagger-ui-bundle.js", "favicon.png"]:
            url = f"/static-offline-docs/{asset}"
            assert url in docs.text
            response = client.get(url)
            assert response.status_code == 200
            assert response.content

        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "200" in openapi.json()["paths"]["/health"]["get"]["responses"]
