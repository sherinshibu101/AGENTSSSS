from typing import Any
from uuid import uuid4

from langgraph.types import Command

from supportflow.agent import SupportNodes, build_support_graph
from supportflow.config import Settings
from supportflow.contextual_rag import ContextualRAG
from supportflow.memory import build_checkpointer, build_memory_store
from supportflow.models import ApprovalRequest, Citation, SupportRequest, SupportResponse
from supportflow.observability import Observability
from supportflow.providers import EmbeddingProvider, GenerationProvider
from supportflow.tools import SupportToolRegistry


class SupportService:
    def __init__(
        self,
        settings: Settings,
        generator: GenerationProvider,
        embeddings: EmbeddingProvider,
        rag: ContextualRAG,
        observability: Observability | None = None,
    ) -> None:
        if not settings.jira_mock_mode and not settings.staff_api_key:
            raise ValueError("STAFF_API_KEY is required when real Jira writes are enabled")
        self.settings, self.generator, self.embeddings, self.rag = (
            settings,
            generator,
            embeddings,
            rag,
        )
        self.observability = observability or Observability(settings)
        self.memory_store = build_memory_store(settings, embeddings)
        self.tools = SupportToolRegistry(settings, self.observability)
        self.graph = build_support_graph(
            SupportNodes(settings, generator, rag, self.memory_store, self.tools),
            build_checkpointer(settings),
        )

    def answer(self, request: SupportRequest) -> SupportResponse:
        workflow_id = request.workflow_id or str(uuid4())
        actions = request.selected_actions()
        metadata = {
            "operation": "answer",
            "requested_actions": actions,
            "has_customer_context": bool(request.customer_id),
            "has_ticket_context": bool(request.ticket_id),
        }
        tags = ["supportflow", "answer", *(f"action:{action}" for action in actions)]
        with self.observability.workflow(tags=tags, metadata=metadata):
            state = self.graph.invoke(
                {
                    "workflow_id": workflow_id,
                    "question": request.question,
                    "requested_actions": actions,
                    "search_domains": request.search_domains,
                    "customer_id": request.customer_id,
                    "ticket_id": request.ticket_id,
                    "audit_log": [],
                },
                config=self._config(workflow_id, tags, metadata),
            )
        return self._response(workflow_id, state)

    def decide(
        self,
        workflow_id: str,
        request: ApprovalRequest,
        approved_by: str = "local-test",
    ) -> SupportResponse:
        metadata = {"operation": "approval", "decision": request.action}
        tags = ["supportflow", "approval", f"decision:{request.action}"]
        with self.observability.workflow(tags=tags, metadata=metadata):
            state = self.graph.invoke(
                Command(resume={**request.model_dump(), "approved_by": approved_by}),
                config=self._config(workflow_id, tags, metadata),
            )
        return self._response(workflow_id, state)

    @staticmethod
    def _config(
        workflow_id: str,
        tags: list[str],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": workflow_id},
            "run_name": "supportflow-agent",
            "tags": tags,
            "metadata": metadata,
        }

    @staticmethod
    def _response(workflow_id: str, state: dict[str, Any]) -> SupportResponse:
        requires_review = bool(state.get("requires_human_review"))
        status = state.get("status") or (
            "pending_human_approval" if requires_review else "ready_for_agent"
        )
        return SupportResponse(
            workflow_id=workflow_id,
            answer=state.get("answer", ""),
            citations=[Citation.model_validate(item) for item in state.get("citations", [])],
            customer=state.get("customer"),
            ticket=state.get("ticket"),
            issue_category=state.get("issue_category", "other"),
            memories=state.get("memories", []),
            requires_human_review=requires_review,
            risk_reasons=state.get("risk_reasons", []),
            security_flags=state.get("security_flags", []),
            status=status,
            audit_log=state.get("audit_log", []),
            pending_tool_call=state.get("pending_tool_call"),
            tool_results=state.get("tool_results", []),
            web_results=state.get("web_results", []),
        )
