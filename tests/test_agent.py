from supportflow.agent.nodes import assess_risk, classify_question
from supportflow.config import Settings
from supportflow.models import ApprovalRequest, Citation, SupportRequest
from supportflow.service import SupportService


class FakeProvider:
    def generate(self, prompt: str) -> str:
        return "Please follow the retrieved policy [test-policy-000]."


class FakeEmbeddings:
    def embed(self, text: str, task_type: str) -> list[float]:
        return [1.0, 0.0]


class FakeRAG:
    def search(self, query: str) -> list[Citation]:
        return [
            Citation(
                document_id="test-policy",
                title="Test Policy",
                chunk_id="test-policy-000",
                excerpt="A support agent should follow the documented procedure.",
                distance=0.1,
            )
        ]


def build_service() -> SupportService:
    settings = Settings(
        gemini_api_key="test",
        data_root="./data/data",
        redis_url="",
        qdrant_url="",
        jira_mock_mode=True,
        tavily_mock_mode=True,
        tavily_allowed_domains="example.com",
    )
    return SupportService(
        settings,
        FakeProvider(),
        FakeEmbeddings(),
        FakeRAG(),
    )  # type: ignore[arg-type]


def test_risk_detection_uses_category_and_order_value() -> None:
    reasons = assess_risk(
        "Can this refund be approved?",
        "high_value_refund",
        None,
        {"order": {"order_value_inr": "15000"}},
    )
    assert "High-risk category: high_value_refund" in reasons
    assert "Value is INR 10,000 or above" in reasons

    carrier_reasons = assess_risk(
        "The carrier investigation has been unresolved for three days",
        "missing_delivery",
        None,
        None,
    )
    assert "Carrier investigation is unresolved for 48 hours or more" in carrier_reasons


def test_classification_uses_question_without_ticket() -> None:
    assert classify_question("My account was hacked", None) == "account_takeover"
    assert classify_question("Someone else logged into my account", None) == "account_takeover"
    assert classify_question("I want to erase my profile", None) == "privacy_complaint"


def test_low_risk_workflow_finishes() -> None:
    response = build_service().answer(SupportRequest(question="How long does delivery take?"))
    assert response.status == "ready_for_agent"
    assert response.requires_human_review is False
    assert response.issue_category == "general_support"
    assert [event["node"] for event in response.audit_log] == [
        "inspect_input",
        "load_context",
        "classify",
        "recall_memory",
        "web_search",
        "retrieve",
        "assess_risk",
        "draft",
        "guard_output",
        "prepare_tool",
        "ready",
    ]


def test_high_risk_workflow_pauses_and_resumes() -> None:
    service = build_service()
    pending = service.answer(SupportRequest(question="My account was hacked"))
    assert pending.status == "pending_human_approval"
    assert pending.requires_human_review is True

    approved = service.decide(pending.workflow_id, ApprovalRequest(action="approve"))
    assert approved.status == "approved"
    assert approved.audit_log[-1]["node"] == "human_approval"


def test_approved_outcome_becomes_customer_memory() -> None:
    service = build_service()
    pending = service.answer(
        SupportRequest(question="My account was hacked", customer_id="CUST-1008")
    )
    service.decide(pending.workflow_id, ApprovalRequest(action="approve"))

    follow_up = service.answer(
        SupportRequest(question="What happened with my account?", customer_id="CUST-1008")
    )
    assert len(follow_up.memories) == 1
    assert follow_up.memories[0]["memory_type"] == "episodic"

    other_customer = service.answer(
        SupportRequest(question="What happened with my account?", customer_id="CUST-1009")
    )
    assert other_customer.memories == []


def test_jira_write_waits_for_approval_and_is_idempotent() -> None:
    service = build_service()
    request = SupportRequest(
        question="Create an operations task for this delayed delivery",
        ticket_id="TKT-2005",
        requested_action="create_jira_issue",
    )

    pending = service.answer(request)
    assert pending.status == "pending_tool_approval"
    assert pending.pending_tool_call is not None
    assert pending.tool_results == []

    executed = service.decide(pending.workflow_id, ApprovalRequest(action="approve"))
    assert executed.status == "tool_executed"
    assert executed.tool_results[0]["mode"] == "mock"
    assert executed.tool_results[0]["idempotent_replay"] is False

    repeated = service.answer(request)
    replayed = service.decide(repeated.workflow_id, ApprovalRequest(action="approve"))
    assert replayed.tool_results[0]["issue_key"] == executed.tool_results[0]["issue_key"]
    assert replayed.tool_results[0]["idempotent_replay"] is True


def test_rejected_jira_write_does_not_execute() -> None:
    service = build_service()
    pending = service.answer(SupportRequest(
        question="Create a Jira task for this delayed delivery",
        ticket_id="TKT-2005",
        requested_action="create_jira_issue",
    ))
    rejected = service.decide(pending.workflow_id, ApprovalRequest(action="reject"))
    assert rejected.status == "tool_rejected"
    assert rejected.tool_results == []


def test_web_search_is_read_only_and_does_not_pause() -> None:
    service = build_service()
    response = service.answer(SupportRequest(
        question="What are the latest delivery product updates?",
        requested_action="search_product_updates",
        search_domains=["example.com"],
    ))
    assert response.status == "ready_for_agent"
    assert response.pending_tool_call is None
    assert response.web_results[0]["title"] == "Mock product update"
    assert any(
        event["node"] == "tool:search_product_updates" for event in response.audit_log
    )


def test_tavily_results_flow_into_approved_jira_write() -> None:
    service = build_service()
    pending = service.answer(
        SupportRequest(
            question="Compare competitor delivery updates and create a Jira research task",
            ticket_id="TKT-2005",
            requested_actions=["search_product_updates", "create_jira_issue"],
            search_domains=["example.com"],
        )
    )

    assert pending.status == "pending_tool_approval"
    assert pending.web_results[0]["url"] == "https://example.com/product-updates"
    assert pending.tool_results == []
    assert pending.pending_tool_call is not None
    assert "https://example.com/product-updates" in pending.pending_tool_call[
        "arguments"
    ]["description"]

    completed = service.decide(
        pending.workflow_id,
        ApprovalRequest(action="approve"),
        approved_by="test-agent",
    )

    assert completed.status == "tool_executed"
    assert len(completed.tool_results) == 1
    assert completed.tool_results[0]["tool"] == "create_jira_issue"
    nodes = [event["node"] for event in completed.audit_log]
    assert nodes.index("tool:search_product_updates") < nodes.index("prepare_tool")
    assert nodes.index("prepare_tool") < nodes.index("tool:create_jira_issue")
