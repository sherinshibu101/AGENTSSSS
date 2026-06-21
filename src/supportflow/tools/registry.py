from hashlib import sha256
from typing import Any

from supportflow.config import Settings
from supportflow.loaders import find_csv_record, find_csv_records
from supportflow.observability import Observability
from supportflow.tools.idempotency import build_idempotency_store
from supportflow.tools.jira import JiraTool
from supportflow.tools.schemas import CustomerLookupInput, OrderLookupInput, TicketHistoryInput
from supportflow.tools.tavily import TavilySearchTool


class SupportToolRegistry:
    READ_TOOLS = {
        "get_customer",
        "get_order",
        "get_ticket_history",
        "search_product_updates",
    }
    WRITE_TOOLS = {"create_jira_issue"}

    def __init__(
        self,
        settings: Settings,
        observability: Observability | None = None,
    ) -> None:
        self.settings = settings
        self.observability = observability or Observability(settings)
        self.idempotency = build_idempotency_store(settings)
        self.jira = JiraTool(settings, self.idempotency)
        self.tavily = TavilySearchTool(settings)

    def execute_read(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.READ_TOOLS:
            raise ValueError(f"Read tool is not allowlisted: {name}")
        with self.observability.span(
            f"tool.{name}",
            run_type="tool",
            inputs={"arguments": arguments},
            tags=["tool", "read-only", name],
            metadata={"tool": name, "write": False},
        ) as run:
            result = self._execute_read(name, arguments)
            self.observability.finish(run, {"result": result})
            return result

    def _execute_read(self, name: str, arguments: dict[str, Any]) -> Any:
        imports = self.settings.data_path / "imports"
        if name == "get_customer":
            request = CustomerLookupInput.model_validate(arguments)
            return find_csv_record(imports / "customers.csv", "customer_id", request.customer_id)
        if name == "get_order":
            request = OrderLookupInput.model_validate(arguments)
            return find_csv_record(imports / "orders.csv", "order_id", request.order_id)
        if name == "search_product_updates":
            return self.tavily.search(arguments)
        request = TicketHistoryInput.model_validate(arguments)
        ticket = find_csv_record(imports / "tickets.csv", "ticket_id", request.ticket_id)
        return {
            "ticket": ticket,
            "messages": find_csv_records(
                imports / "ticket_messages.csv", "ticket_id", request.ticket_id
            ),
        }

    def execute_write(
        self,
        name: str,
        arguments: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        if name not in self.WRITE_TOOLS:
            raise ValueError(f"Write tool is not allowlisted: {name}")
        with self.observability.span(
            f"tool.{name}",
            run_type="tool",
            inputs={"arguments": arguments},
            tags=["tool", "external-write", name],
            metadata={"tool": name, "write": True},
        ) as run:
            if name != "create_jira_issue":
                raise ValueError(f"Unsupported write tool: {name}")
            result = self.jira.create(arguments, idempotency_key)
            self.observability.finish(
                run,
                {
                    "tool": result.get("tool"),
                    "mode": result.get("mode"),
                    "idempotent_replay": result.get("idempotent_replay"),
                },
            )
            return result

    @staticmethod
    def jira_idempotency_key(ticket_id: str | None, question: str) -> str:
        identity = f"jira:{ticket_id or 'no-ticket'}:{question.strip().casefold()}"
        return sha256(identity.encode()).hexdigest()
