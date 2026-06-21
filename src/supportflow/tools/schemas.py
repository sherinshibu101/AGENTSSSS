from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator


class CustomerLookupInput(BaseModel):
    customer_id: str = Field(pattern=r"^CUST-\d+$")


class OrderLookupInput(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d+$")


class TicketHistoryInput(BaseModel):
    ticket_id: str = Field(pattern=r"^TKT-\d+$")


class CreateJiraIssueInput(BaseModel):
    project_key: str = Field(pattern=r"^[A-Z][A-Z0-9_]{1,19}$")
    summary: str = Field(min_length=5, max_length=255)
    description: str = Field(min_length=10, max_length=10_000)
    issue_type: str = Field(default="Task", min_length=1, max_length=100)


class SearchProductUpdatesInput(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    include_domains: list[str] = Field(default_factory=list, max_length=10)
    max_results: int = Field(default=5, ge=1, le=5)
    topic: Literal["general", "news"] = "news"

    @field_validator("include_domains")
    @classmethod
    def validate_domains(cls, domains: list[str]) -> list[str]:
        cleaned = []
        for domain in domains:
            value = domain.strip().casefold()
            if not value or "/" in value or ":" in value or " " in value:
                raise ValueError("Search domains must be hostnames without paths")
            cleaned.append(value)
        return cleaned


class JiraConnectionConfig(BaseModel):
    base_url: HttpUrl
    email: str = Field(min_length=3)
    api_token: str = Field(min_length=8)

    @field_validator("base_url")
    @classmethod
    def require_https(cls, value: HttpUrl) -> HttpUrl:
        if value.scheme != "https":
            raise ValueError("Jira base URL must use HTTPS")
        return value
