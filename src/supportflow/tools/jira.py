from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

import httpx

from supportflow.config import Settings
from supportflow.tools.idempotency import IdempotencyStore
from supportflow.tools.schemas import CreateJiraIssueInput, JiraConnectionConfig


class JiraTool:
    name = "create_jira_issue"
    requires_approval = True

    def __init__(self, settings: Settings, idempotency: IdempotencyStore) -> None:
        self.settings = settings
        self.idempotency = idempotency

    def create(self, arguments: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        payload = CreateJiraIssueInput.model_validate(arguments)
        with self.idempotency.lock(idempotency_key):
            if cached := self.idempotency.get(idempotency_key):
                return {**cached, "idempotent_replay": True}

            result = (
                self._mock_create(payload, idempotency_key)
                if self.settings.jira_mock_mode
                else self._real_create(payload)
            )
            result.update({
                "tool": self.name,
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "executed_at": datetime.now(UTC).isoformat(),
            })
            self.idempotency.set(idempotency_key, result)
            return result

    @staticmethod
    def _mock_create(payload: CreateJiraIssueInput, idempotency_key: str) -> dict[str, Any]:
        suffix = sha256(idempotency_key.encode()).hexdigest()[:8].upper()
        return {
            "mode": "mock",
            "issue_key": f"MOCK-{suffix}",
            "summary": payload.summary,
            "project_key": payload.project_key,
        }

    def _real_create(self, payload: CreateJiraIssueInput) -> dict[str, Any]:
        config = JiraConnectionConfig(
            base_url=self.settings.jira_base_url,
            email=self.settings.jira_email,
            api_token=self.settings.jira_api_token,
        )
        body = {
            "fields": {
                "project": {"key": payload.project_key},
                "summary": payload.summary,
                "issuetype": {"name": payload.issue_type},
                "description": {
                    "type": "doc",
                    "version": 1,
                    "content": [{
                        "type": "paragraph",
                        "content": [{"type": "text", "text": payload.description}],
                    }],
                },
            }
        }
        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(
                    f"{str(config.base_url).rstrip('/')}/rest/api/3/issue",
                    auth=(config.email, config.api_token),
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                    json=body,
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Jira rejected issue creation with HTTP {exc.response.status_code}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError("Jira could not be reached") from exc
        return {
            "mode": "jira",
            "issue_key": data["key"],
            "issue_id": data["id"],
            "issue_url": f"{str(config.base_url).rstrip('/')}/browse/{data['key']}",
            "summary": payload.summary,
            "project_key": payload.project_key,
        }
