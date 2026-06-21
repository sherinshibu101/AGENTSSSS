from typing import Any

import httpx


class SupportFlowAPIError(RuntimeError):
    pass


class SupportFlowAPI:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
        )

    def health(self) -> bool:
        try:
            response = self.client.get("/health")
            return response.is_success and response.json().get("status") == "ok"
        except (httpx.HTTPError, ValueError):
            return False

    def answer(
        self,
        payload: dict[str, Any],
        *,
        staff_api_key: str = "",
        staff_id: str = "streamlit-staff",
    ) -> dict[str, Any]:
        headers = {"X-Staff-Id": staff_id}
        if staff_api_key:
            headers["X-Staff-API-Key"] = staff_api_key
        return self._request("POST", "/support/answer", json=payload, headers=headers)

    def decide(
        self,
        workflow_id: str,
        payload: dict[str, Any],
        *,
        staff_api_key: str = "",
        staff_id: str = "streamlit-staff",
    ) -> dict[str, Any]:
        headers = {"X-Staff-Id": staff_id}
        if staff_api_key:
            headers["X-Staff-API-Key"] = staff_api_key
        return self._request(
            "POST",
            f"/support/approvals/{workflow_id}",
            json=payload,
            headers=headers,
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self.client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail", exc.response.text)
            except ValueError:
                detail = exc.response.text
            raise SupportFlowAPIError(str(detail)) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise SupportFlowAPIError(f"SupportFlow API is unavailable: {exc}") from exc
