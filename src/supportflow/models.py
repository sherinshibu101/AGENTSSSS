from typing import Any, Literal

from pydantic import BaseModel, Field


ActionName = Literal["create_jira_issue", "search_product_updates"]


class KnowledgeDocument(BaseModel):
    document_id: str
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeChunk(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    original_text: str
    contextual_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def embedding_text(self) -> str:
        return f"{self.contextual_text}\n\n{self.original_text}"


class SupportRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4_000)
    customer_id: str | None = None
    ticket_id: str | None = None
    workflow_id: str | None = None
    requested_action: ActionName | None = None
    requested_actions: list[ActionName] = Field(default_factory=list, max_length=2)
    search_domains: list[str] = Field(default_factory=list, max_length=10)

    def selected_actions(self) -> list[str]:
        actions = list(self.requested_actions)
        if self.requested_action and self.requested_action not in actions:
            actions.append(self.requested_action)
        return actions


class ApprovalRequest(BaseModel):
    action: str = Field(pattern="^(approve|edit|reject)$")
    edited_answer: str | None = None


class Citation(BaseModel):
    document_id: str
    title: str
    chunk_id: str
    excerpt: str
    distance: float | None = None


class SupportResponse(BaseModel):
    workflow_id: str
    answer: str
    citations: list[Citation]
    customer: dict[str, Any] | None = None
    ticket: dict[str, Any] | None = None
    issue_category: str = "other"
    memories: list[dict[str, Any]] = Field(default_factory=list)
    requires_human_review: bool = False
    risk_reasons: list[str] = Field(default_factory=list)
    security_flags: list[str] = Field(default_factory=list)
    status: str = "ready_for_agent"
    audit_log: list[dict[str, str]] = Field(default_factory=list)
    pending_tool_call: dict[str, Any] | None = None
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    web_results: list[dict[str, Any]] = Field(default_factory=list)
