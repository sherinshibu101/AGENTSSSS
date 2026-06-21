import time
from typing import Any

import httpx

from supportflow.config import Settings
from supportflow.observability import Observability


class GroqGenerationError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class GroqGenerationProvider:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        observability: Observability | None = None,
    ) -> None:
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required for text generation")
        if not settings.groq_generation_model:
            raise ValueError("GROQ_GENERATION_MODEL is required")
        self.settings = settings
        self.observability = observability or Observability(settings)
        self.client = httpx.Client(
            base_url=f"{settings.groq_base_url.rstrip('/')}/",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            timeout=settings.groq_timeout_seconds,
            transport=transport,
        )

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        max_attempts: int = 4,
    ) -> str:
        selected_model = model or self.settings.groq_generation_model
        with self.observability.span(
            "groq.generate",
            run_type="llm",
            inputs={"prompt": prompt},
            tags=["groq", "generation"],
            metadata={"provider": "groq", "model": selected_model},
        ) as run:
            content = self._generate(prompt, selected_model, max_attempts)
            self.observability.finish(
                run,
                {"content": content, "response_characters": len(content)},
            )
            return content

    def _generate(self, prompt: str, selected_model: str, max_attempts: int) -> str:
        for attempt in range(max_attempts):
            try:
                response = self.client.post(
                    "chat/completions",
                    json={
                        "model": selected_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                    },
                )
            except httpx.HTTPError as exc:
                if attempt == max_attempts - 1:
                    raise GroqGenerationError(
                        f"Groq request failed: {exc}", retryable=True
                    ) from exc
                self._wait(attempt)
                continue

            if response.is_success:
                return self._content(response)

            retryable = response.status_code == 429 or response.status_code >= 500
            if retryable and attempt < max_attempts - 1:
                self._wait(attempt, response)
                continue
            detail = self._error_detail(response)
            raise GroqGenerationError(
                f"Groq generation failed ({response.status_code}): {detail}",
                retryable=retryable,
            )
        raise GroqGenerationError("Groq generation failed after all retry attempts")

    @staticmethod
    def _content(response: httpx.Response) -> str:
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GroqGenerationError("Groq returned an invalid response") from exc
        if not isinstance(content, str) or not content.strip():
            raise GroqGenerationError("Groq returned an empty response")
        return content

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            body: Any = response.json()
            return str(body.get("error", {}).get("message") or body.get("error") or response.text)
        except ValueError:
            return response.text[:300]

    @staticmethod
    def _wait(attempt: int, response: httpx.Response | None = None) -> None:
        retry_after = response.headers.get("retry-after") if response else None
        try:
            delay = min(float(retry_after), 30.0) if retry_after else 2.0 * (2**attempt)
        except ValueError:
            delay = 2.0 * (2**attempt)
        print(f"Groq is temporarily unavailable; retrying in {delay:g} seconds...")
        time.sleep(delay)
