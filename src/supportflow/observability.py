import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langsmith import Client, trace
from langsmith.run_helpers import tracing_context

from supportflow.config import Settings


SECRET_KEYS = {
    "api_key",
    "api_token",
    "authorization",
    "password",
    "secret",
    "staff_api_key",
    "token",
}
PII_KEYS = {
    "address",
    "customer_id",
    "email",
    "name",
    "order_id",
    "phone",
    "ticket_id",
}
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
INTERNAL_ID = re.compile(r"\b(?:CUST|ORD|TKT)-\d+\b", re.IGNORECASE)


def redact_trace_data(value: Any) -> Any:
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            normalized = str(key).casefold()
            is_secret = normalized in SECRET_KEYS or any(
                marker in normalized
                for marker in ("api_key", "api_token", "authorization", "password", "secret")
            )
            if is_secret:
                redacted[key] = "[SECRET REDACTED]"
            elif normalized in PII_KEYS:
                redacted[key] = "[PII REDACTED]"
            else:
                redacted[key] = redact_trace_data(item)
        return redacted
    if isinstance(value, list):
        return [redact_trace_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_trace_data(item) for item in value)
    if isinstance(value, str):
        sanitized = EMAIL.sub("[EMAIL REDACTED]", value)
        sanitized = INTERNAL_ID.sub("[INTERNAL ID REDACTED]", sanitized)
        return sanitized[:10_000]
    return value


class Observability:
    def __init__(self, settings: Settings) -> None:
        self.enabled = settings.langsmith_tracing
        self.project = settings.langsmith_project
        self.client: Client | None = None
        if not self.enabled:
            return
        if not settings.langsmith_api_key:
            raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true")
        self.client = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key,
            anonymizer=redact_trace_data if settings.langsmith_capture_content else None,
            hide_inputs=not settings.langsmith_capture_content,
            hide_outputs=not settings.langsmith_capture_content,
            hide_metadata=redact_trace_data,
            tracing_error_callback=lambda exc: print(f"LangSmith tracing error: {exc}"),
        )

    @contextmanager
    def workflow(
        self,
        *,
        tags: list[str],
        metadata: dict[str, Any],
    ) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        with tracing_context(
            enabled=True,
            client=self.client,
            project_name=self.project,
            tags=tags,
            metadata=redact_trace_data(metadata),
        ):
            yield

    @contextmanager
    def span(
        self,
        name: str,
        *,
        run_type: str,
        inputs: dict[str, Any],
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any | None]:
        if not self.enabled:
            yield None
            return
        with trace(
            name,
            run_type=run_type,
            inputs=inputs,
            client=self.client,
            project_name=self.project,
            tags=tags,
            metadata=redact_trace_data(metadata or {}),
        ) as run:
            yield run

    @staticmethod
    def finish(run: Any | None, outputs: dict[str, Any]) -> None:
        if run is not None:
            run.end(outputs=outputs)
