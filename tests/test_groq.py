import json

import httpx
import pytest

from supportflow.config import Settings
from supportflow.groq import GroqGenerationError, GroqGenerationProvider


def test_groq_generation_uses_configured_model_and_authentication() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["authorization"] = request.headers["Authorization"]
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Grounded response"}}]},
        )

    settings = Settings(
        gemini_api_key="gemini-test",
        groq_api_key="groq-test",
        groq_generation_model="test-model",
        redis_url="",
        qdrant_url="",
    )
    provider = GroqGenerationProvider(settings, transport=httpx.MockTransport(handler))

    assert provider.generate("Support question") == "Grounded response"
    assert captured["authorization"] == "Bearer groq-test"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["payload"] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Support question"}],
        "temperature": 0.1,
    }


def test_groq_generation_surfaces_non_retryable_api_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "Model is invalid"}})

    settings = Settings(
        groq_api_key="groq-test",
        groq_generation_model="bad-model",
    )
    provider = GroqGenerationProvider(settings, transport=httpx.MockTransport(handler))

    with pytest.raises(GroqGenerationError, match="Model is invalid"):
        provider.generate("Support question", max_attempts=1)
