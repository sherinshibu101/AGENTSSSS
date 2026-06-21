import pytest

from supportflow.config import Settings
from supportflow.observability import Observability, redact_trace_data


def test_trace_redaction_removes_nested_secrets_and_pii() -> None:
    payload = {
        "customer": {
            "customer_id": "CUST-1001",
            "name": "Example Person",
            "email": "person@example.test",
        },
        "question": "Check TKT-2005 for person@example.test",
        "headers": {"authorization": "Bearer private"},
        "settings": {"groq_api_key": "gsk_private"},
    }

    redacted = redact_trace_data(payload)

    assert redacted["customer"] == {
        "customer_id": "[PII REDACTED]",
        "name": "[PII REDACTED]",
        "email": "[PII REDACTED]",
    }
    assert redacted["question"] == "Check [INTERNAL ID REDACTED] for [EMAIL REDACTED]"
    assert redacted["headers"]["authorization"] == "[SECRET REDACTED]"
    assert redacted["settings"]["groq_api_key"] == "[SECRET REDACTED]"


def test_langsmith_is_disabled_by_default() -> None:
    observability = Observability(Settings(langsmith_tracing=False))

    assert observability.enabled is False
    assert observability.client is None


def test_enabled_langsmith_requires_api_key() -> None:
    with pytest.raises(ValueError, match="LANGSMITH_API_KEY"):
        Observability(Settings(langsmith_tracing=True, langsmith_api_key=""))
