import time

from google import genai
from google.genai.errors import ServerError

from supportflow.config import Settings
from supportflow.observability import Observability


class GeminiEmbeddingProvider:
    def __init__(
        self,
        settings: Settings,
        observability: Observability | None = None,
    ) -> None:
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for embeddings")
        self.settings = settings
        self.observability = observability or Observability(settings)
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def embed(self, text: str, task_type: str, max_attempts: int = 4) -> list[float]:
        with self.observability.span(
            "gemini.embed",
            run_type="embedding",
            inputs={"text": text},
            tags=["gemini", "embedding"],
            metadata={
                "provider": "gemini",
                "model": self.settings.gemini_embedding_model,
                "task_type": task_type,
            },
        ) as run:
            embedding = self._embed(text, task_type, max_attempts)
            self.observability.finish(run, {"vector_dimensions": len(embedding)})
            return embedding

    def _embed(self, text: str, task_type: str, max_attempts: int) -> list[float]:
        for attempt in range(max_attempts):
            try:
                response = self.client.models.embed_content(
                    model=self.settings.gemini_embedding_model,
                    contents=text,
                    config={"task_type": task_type},
                )
                if not response.embeddings:
                    raise RuntimeError("Gemini returned no embedding")
                return response.embeddings[0].values
            except ServerError as exc:
                is_temporary = "503" in str(exc) or "UNAVAILABLE" in str(exc)
                if not is_temporary or attempt == max_attempts - 1:
                    raise
                delay = 2 * (2**attempt)
                print(f"Gemini embeddings are temporarily busy; retrying in {delay} seconds...")
                time.sleep(delay)
        raise RuntimeError("Gemini embedding failed after all retry attempts")
