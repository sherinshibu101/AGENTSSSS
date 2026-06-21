from fastapi.testclient import TestClient

from supportflow.api import app, get_service
from supportflow.config import Settings


class ProtectedService:
    settings = Settings(staff_api_key="correct-key")


def test_answer_endpoint_rejects_missing_staff_key() -> None:
    app.dependency_overrides[get_service] = lambda: ProtectedService()
    try:
        response = TestClient(app).post(
            "/support/answer",
            json={"question": "Where is my order?"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid staff API key"


def test_approval_endpoint_rejects_invalid_staff_key() -> None:
    app.dependency_overrides[get_service] = lambda: ProtectedService()
    try:
        response = TestClient(app).post(
            "/support/approvals/workflow-1",
            json={"action": "approve"},
            headers={"X-Staff-API-Key": "wrong-key"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid staff API key"
