"""
FastAPI surface next to the Gradio UI.

Endpoints:
    POST /search_and_answer
    POST /save-canvas/{session_id}
    GET  /export-evidence/{session_id}
    GET  /audit/{session_id}
    GET  /health
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import audit_store
import settings
from evidence_pack import pack_from_session
from rag_service import RAGApplication
from security import enforce_rate_limit, gradio_auth_dependency, require_api_token

logger = logging.getLogger(__name__)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=10)
    use_web_verification: bool = True


class SearchResponse(BaseModel):
    session_id: str
    query: str
    answer: str
    grounding_score: float
    hallucination_count: int
    is_reliable: bool
    reference_models: List[Any]
    canvas: Optional[Dict[str, Any]] = None
    used_web_verification: bool = False


class SaveCanvasRequest(BaseModel):
    instruction: Optional[str] = None
    output: Optional[str] = None


def create_app(rag_app: RAGApplication, *, mount_ui: Optional[bool] = None) -> FastAPI:
    app = FastAPI(
        title="RAG BMC",
        description=(
            "DB-first Business Model Canvas RAG with an integrity-checkable "
            "evidence pack (canonical JSON + SHA-256, not a digital signature) "
            "and a hash-chained audit log."
        ),
        version="1.1.0",
    )
    app.state.rag_app = rag_app
    audit_store.init_store()

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok" if rag_app.rag_service.is_ready else "degraded",
            "models": len(rag_app.rag_service.bmc_models),
            "store": audit_store.store_mode(),
        }

    @app.post("/search_and_answer", response_model=SearchResponse)
    def search_and_answer(body: SearchRequest, request: Request) -> SearchResponse:
        require_api_token(request)
        enforce_rate_limit(request, "search")
        answer, _, used_web, session = rag_app.search_and_answer(
            body.query,
            top_k=body.top_k,
            use_web_verification=body.use_web_verification,
        )
        session_id = session.get("session_id")
        if not session_id:
            raise HTTPException(status_code=400, detail=answer)
        record = audit_store.get_session(session_id) or {}
        validation = session.get("validation") or {}
        return SearchResponse(
            session_id=session_id,
            query=body.query,
            answer=answer,
            grounding_score=float(validation.get("overall_grounding_score") or record.get("grounding_score") or 0.0),
            hallucination_count=int(
                validation.get("hallucination_count")
                if validation.get("hallucination_count") is not None
                else record.get("hallucination_count") or 0
            ),
            is_reliable=bool(
                float(validation.get("overall_grounding_score") or 0.0) >= 0.6
                and int(validation.get("hallucination_count") or 0) == 0
            ),
            reference_models=list(record.get("reference_models") or []),
            canvas=session.get("model"),
            used_web_verification=used_web,
        )

    @app.post("/save-canvas/{session_id}")
    def save_canvas(session_id: str, request: Request, body: Optional[SaveCanvasRequest] = None) -> dict:
        require_api_token(request)
        enforce_rate_limit(request, "save")
        if not settings.allow_canvas_persistence():
            raise HTTPException(status_code=403, detail=settings.CANVAS_PERSISTENCE_DISABLED)
        record = audit_store.get_session(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="session_not_found")
        stored = (record.get("session") or {}).get("model") or {}
        model = {
            "instruction": (body.instruction if body and body.instruction else stored.get("instruction") or ""),
            "output": (body.output if body and body.output else stored.get("output") or ""),
        }
        if not model["instruction"] or not model["output"]:
            raise HTTPException(status_code=400, detail="No canvas available to save")
        message, success = rag_app.validate_and_save_model(model, session_id=session_id)
        return {"session_id": session_id, "saved": success, "message": message}

    @app.get(
        "/export-evidence/{session_id}",
        summary="Integrity-checkable evidence pack",
        description=(
            "Canonical JSON plus SHA-256 of the session. The hash is an "
            "integrity check of later edits. It is not a digital signature "
            "and this API does not use a signing key."
        ),
    )
    def export_evidence(session_id: str, request: Request) -> dict:
        require_api_token(request)
        enforce_rate_limit(request, "export")
        record = audit_store.get_session(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail="session_not_found")
        pack = pack_from_session(record)
        try:
            audit_store.append_session_event(
                session_id,
                "evidence.exported",
                {"sha256": pack["sha256"], "grounding_score": pack["grounding_score"]},
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="session_not_found") from None
        return pack

    @app.get("/audit/{session_id}")
    def audit(session_id: str, request: Request) -> dict:
        require_api_token(request)
        enforce_rate_limit(request, "audit")
        if audit_store.get_session(session_id) is None:
            raise HTTPException(status_code=404, detail="session_not_found")
        return audit_store.verify_audit_chain(session_id)

    want_ui = settings.enable_gradio_ui() if mount_ui is None else bool(mount_ui)
    if want_ui and not settings.enable_gradio_ui():
        want_ui = False
    if want_ui:
        import gradio as gr

        from gradio_ui import create_interface

        interface = create_interface(rag_app)
        mount_kwargs: Dict[str, Any] = {"path": "/"}
        if settings.api_access_token():
            mount_kwargs["auth_dependency"] = gradio_auth_dependency
            mount_kwargs["auth_message"] = (
                "This UI is gated by API_ACCESS_TOKEN. Send X-API-Key, "
                "Authorization: Bearer, or HTTP Basic "
                "(GRADIO_USERNAME / GRADIO_PASSWORD; password defaults to the token)."
            )
        return gr.mount_gradio_app(app, interface, **mount_kwargs)
    return app
