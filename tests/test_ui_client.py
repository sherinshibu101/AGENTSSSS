import httpx
import pytest

from supportflow.ui_client import SupportFlowAPI, SupportFlowAPIError


def test_ui_client_sends_staff_headers_with_questions() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["key"] = request.headers["X-Staff-API-Key"]
        captured["staff"] = request.headers["X-Staff-Id"]
        return httpx.Response(200, json={"status": "ready_for_agent"})

    client = SupportFlowAPI(
        "http://supportflow.test",
        transport=httpx.MockTransport(handler),
    )
    result = client.answer(
        {"question": "Where is my order?"},
        staff_api_key="secret",
        staff_id="agent-7",
    )

    assert result["status"] == "ready_for_agent"
    assert captured == {"key": "secret", "staff": "agent-7"}


def test_ui_client_sends_staff_approval_headers() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["key"] = request.headers["X-Staff-API-Key"]
        captured["staff"] = request.headers["X-Staff-Id"]
        return httpx.Response(200, json={"status": "approved"})

    client = SupportFlowAPI(
        "http://supportflow.test",
        transport=httpx.MockTransport(handler),
    )
    result = client.decide(
        "workflow-1",
        {"action": "approve"},
        staff_api_key="secret",
        staff_id="agent-7",
    )

    assert result["status"] == "approved"
    assert captured == {"key": "secret", "staff": "agent-7"}


def test_ui_client_surfaces_api_error_detail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "Invalid staff API key"})

    client = SupportFlowAPI(
        "http://supportflow.test",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SupportFlowAPIError, match="Invalid staff API key"):
        client.decide("workflow-1", {"action": "approve"})
