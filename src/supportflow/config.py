from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    # Accepted only so existing .env files migrate cleanly; generation always uses Groq.
    gemini_generation_model: str = ""
    gemini_evaluation_model: str = ""
    gemini_context_model: str = ""
    groq_api_key: str = ""
    groq_generation_model: str = ""
    groq_context_model: str = ""
    groq_evaluation_model: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_timeout_seconds: float = 90.0
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "supportflow-ai"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_capture_content: bool = False
    top_k: int = 5
    data_root: str = "./data/data"
    redis_url: str = ""
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "supportflow_knowledge"
    jira_mock_mode: bool = True
    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: str = ""
    jira_project_key: str = "SUP"
    jira_task_issue_type: str = "Task"
    jira_incident_issue_type: str = "[System] Incident"
    staff_api_key: str = ""
    tavily_mock_mode: bool = True
    tavily_api_key: str = ""
    tavily_allowed_domains: str = ""
    tavily_cache_ttl_seconds: int = 3600

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def data_path(self) -> Path:
        path = Path(self.data_root)
        return path if path.is_absolute() else self.project_root / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
