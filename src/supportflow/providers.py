from typing import Protocol


class GenerationProvider(Protocol):
    def generate(
        self,
        prompt: str,
        model: str | None = None,
        max_attempts: int = 4,
    ) -> str: ...


class EmbeddingProvider(Protocol):
    def embed(self, text: str, task_type: str) -> list[float]: ...
