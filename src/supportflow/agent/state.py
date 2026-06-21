import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    workflow_id: str
    question: str
    requested_actions: list[str]
    search_domains: list[str]
    customer_id: str | None
    ticket_id: str | None
    customer: dict[str, Any] | None
    ticket: dict[str, Any] | None
    issue_category: str
    memories: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    evidence: str
    risk_reasons: list[str]
    security_flags: list[str]
    requires_human_review: bool
    answer: str
    status: str
    approval: dict[str, Any] | None
    pending_tool_call: dict[str, Any] | None
    tool_results: list[dict[str, Any]]
    web_results: list[dict[str, Any]]
    audit_log: Annotated[list[dict[str, str]], operator.add]
