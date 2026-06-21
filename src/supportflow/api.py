from functools import lru_cache
from secrets import compare_digest

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import RedirectResponse

from supportflow.config import get_settings
from supportflow.contextual_rag import ContextualRAG
from supportflow.gemini import GeminiEmbeddingProvider
from supportflow.groq import GroqGenerationProvider
from supportflow.models import ApprovalRequest, SupportRequest, SupportResponse
from supportflow.observability import Observability
from supportflow.security import SecurityViolation
from supportflow.service import SupportService


app = FastAPI(title="SupportFlow AI", version="0.1.0")


def require_staff_key(configured_key: str, supplied_key: str | None) -> None:
    if configured_key and (
        not supplied_key or not compare_digest(supplied_key, configured_key)
    ):
        raise HTTPException(status_code=401, detail="Invalid staff API key")


@lru_cache
def get_service() -> SupportService:
    settings = get_settings()
    observability = Observability(settings)
    generator = GroqGenerationProvider(settings, observability=observability)
    embeddings = GeminiEmbeddingProvider(settings, observability=observability)
    rag = ContextualRAG(settings, generator, embeddings, observability)
    return SupportService(settings, generator, embeddings, rag, observability)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/support/answer", response_model=SupportResponse)
def answer(
    request: SupportRequest,
    service: SupportService = Depends(get_service),
    staff_api_key: str | None = Header(default=None, alias="X-Staff-API-Key"),
) -> SupportResponse:
    require_staff_key(service.settings.staff_api_key, staff_api_key)
    try:
        return service.answer(request)
    except SecurityViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/support/approvals/{workflow_id}", response_model=SupportResponse)
def decide_approval(
    workflow_id: str,
    request: ApprovalRequest,
    service: SupportService = Depends(get_service),
    staff_api_key: str | None = Header(default=None, alias="X-Staff-API-Key"),
    staff_id: str = Header(default="local-staff", alias="X-Staff-Id"),
) -> SupportResponse:
    require_staff_key(service.settings.staff_api_key, staff_api_key)
    if request.action == "edit" and not request.edited_answer:
        raise HTTPException(status_code=422, detail="edited_answer is required for edit")
    try:
        return service.decide(workflow_id, request, approved_by=staff_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
