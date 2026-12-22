"""ClearDoc FastAPI backend — No-account, session-only Telugu government PDF proofreading."""

from __future__ import annotations

import os
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import SESSION_COOKIE_NAME, Settings, get_settings
from app.exporter import build_export, get_export_capabilities
from app.language_and_proofread import (
    detect_telugu_language,
    generate_available_suggestions,
    get_proofreading_engine_status,
    rebuild_reviewed_text,
)
from app.ocr_service import check_ocr_capability
from app.pdf_processor import (
    compute_sha256,
    extract_pdf_pages,
    validate_pdf_bytes,
)
from app.screening import load_screening_config, screen_document
from app.session_store import (
    DocumentRecord,
    EphemeralSessionStore,
    ReviewEventRecord,
    SuggestionRecord,
)


class SuggestionDecisionRequest(BaseModel):
    action: str = Field(..., pattern="^(accept|edit|dismiss)$")
    new_text: str | None = Field(default=None, max_length=2000)
    request_id: str = Field(..., min_length=8, max_length=128)


class ExportRequest(BaseModel):
    format: str = Field(default="txt", pattern="^(txt|pdf)$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _epoch_to_iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _get_or_create_session_id(request: Request) -> tuple[str, bool]:
    existing = request.cookies.get(SESSION_COOKIE_NAME)
    if existing and 16 <= len(existing) <= 128 and all(
        ch.isalnum() or ch in "-_" for ch in existing
    ):
        return existing, False
    return secrets.token_urlsafe(32), True


def _set_session_cookie(response: Response, session_id: str, settings: Settings) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_id,
        max_age=settings.temp_ttl_minutes * 60,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        path="/",
    )


def _serialize_suggestion(s: SuggestionRecord) -> dict[str, Any]:
    return {
        "id": s.id,
        "document_id": s.document_id,
        "page_number": s.page_number,
        "issue_type": s.issue_type,
        "original_text": s.original_text,
        "proposed_correction": s.proposed_correction,
        "final_text": s.final_text,
        "explanation": s.explanation,
        "confidence": s.confidence,
        "language_code": s.language_code,
        "start_offset": s.start_offset,
        "end_offset": s.end_offset,
        "bounding_boxes": s.bounding_boxes,
        "decision": s.decision,
        "reviewed_at": _epoch_to_iso(s.reviewed_at),
        "source_engine": s.source_engine,
    }


def _serialize_document_summary(doc: DocumentRecord) -> dict[str, Any]:
    pending_counts: dict[str, int] = {}
    total_suggestions = 0
    for p in doc.pages:
        for s in p.suggestions:
            total_suggestions += 1
            if s.decision == "pending":
                pending_counts[s.issue_type] = pending_counts.get(s.issue_type, 0) + 1

    return {
        "id": doc.id,
        "original_filename": doc.original_filename,
        "file_size_bytes": doc.file_size_bytes,
        "page_count": doc.page_count,
        "processing_status": doc.processing_status,
        "screening": doc.screening,
        "language": doc.language,
        "ocr_status": doc.ocr_status,
        "ocr_pdf_available": doc.ocr_pdf_path is not None and doc.ocr_pdf_path.is_file(),
        "ocr_pdf_url": (
            f"/api/documents/{doc.id}/ocr-pdf"
            if (doc.ocr_pdf_path is not None and doc.ocr_pdf_path.is_file())
            else None
        ),
        "ocr_review_required": doc.ocr_review_required,
        "ocr_confirmed": doc.ocr_confirmed,
        "ocr_confirmed_at": _epoch_to_iso(doc.ocr_confirmed_at),
        "proofreading_engines": doc.proofreading_engines,
        "human_review_requested": doc.human_review_requested,
        "human_review_requested_at": _epoch_to_iso(doc.human_review_requested_at),
        "total_suggestions": total_suggestions,
        "pending_by_type": pending_counts,
        "pages": [
            {
                "page_number": p.page_number,
                "extraction_method": p.extraction_method,
                "ocr_language": p.ocr_language,
                "ocr_confidence": p.ocr_confidence,
                "needs_review": p.needs_review,
                "processing_status": p.processing_status,
                "suggestion_count": len(p.suggestions),
                "ocr_note": p.ocr_note,
            }
            for p in doc.pages
        ],
        "expires_at": _epoch_to_iso(doc.expires_at),
        "temporary_only": True,
    }


def create_app(store: EphemeralSessionStore | None = None) -> FastAPI:
    initial_settings = get_settings()
    app_store = store or EphemeralSessionStore(initial_settings.temp_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        app_store.cleanup_expired()
        yield
        # Clean up temporary files created during this process lifecycle on shutdown.
        app_store.wipe_all()

    app = FastAPI(
        title="ClearDoc API (Multilingual Government Document Proofreading)",
        version="0.2.1",
        description="Multilingual government PDF screening, extraction, review, and export API (Telugu dataset active first).",
        lifespan=lifespan,
    )
    app.state.store = app_store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(initial_settings.frontend_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health(cfg: Settings = Depends(get_settings)) -> dict[str, Any]:
        app_store.cleanup_expired()
        ocr = check_ocr_capability(cfg)
        screen_cfg = load_screening_config(cfg)
        has_logo_refs = bool(
            cfg.logo_ref_dir
            and Path(cfg.logo_ref_dir).is_dir()
            and any(
                p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
                for p in Path(cfg.logo_ref_dir).iterdir()
                if p.is_file()
            )
        )
        return {
            "status": "ok",
            "service": "cleardoc-backend",
            "language_scope": "te",
            "language_name": "Telugu",
            "auth_required": False,
            "storage_mode": "session_temp_only",
            "database_required": False,
            "temp_ttl_minutes": cfg.temp_ttl_minutes,
            "max_upload_mb": (
                cfg.max_upload_bytes // (1024 * 1024)
                if cfg.max_upload_bytes is not None
                else None
            ),
            "timestamp": _utc_now_iso(),
            "capabilities": {
                "ocr": ocr.to_dict(),
                "screening": {
                    "reference_mode": screen_cfg.reference_mode,
                    "config_name": screen_cfg.config_name,
                    "logo_references_configured": has_logo_refs,
                    "authenticity_verification": False,
                },
                "proofreading_engines": get_proofreading_engine_status(),
                "exports": get_export_capabilities(cfg),
                "ml_connected": False,
            },
        }

    @app.post("/api/documents")
    async def upload_and_screen(
        request: Request,
        file: UploadFile = File(...),
        cfg: Settings = Depends(get_settings),
    ) -> JSONResponse:
        app_store.cleanup_expired()
        session_id, is_new_session = _get_or_create_session_id(request)

        # Read & validate bytes without logging contents or filename text
        raw_bytes = await file.read()
        valid, err = validate_pdf_bytes(raw_bytes, cfg.max_upload_bytes)
        if not valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "invalid_pdf", "message": err},
            )

        filename = Path(file.filename or "document.pdf").name[:255]
        doc_id = app_store.new_id()
        doc_dir = app_store.create_doc_dir(session_id, doc_id)
        source_pdf = doc_dir / "source.pdf"
        source_pdf.write_bytes(raw_bytes)

        try:
            (
                page_count,
                pages,
                ocr_cap,
                ocr_pdf_path,
                ocr_review_required,
                ocr_error,
            ) = extract_pdf_pages(source_pdf, doc_dir, cfg)
        except ValueError as exc:
            # Clean up immediately on invalid/encrypted/oversized PDF
            import shutil

            shutil.rmtree(doc_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "pdf_parse_failed", "message": str(exc)},
            ) from exc

        ocr_status_payload = ocr_cap.to_dict()
        if ocr_error:
            ocr_status_payload["last_error"] = ocr_error

        # STEP 1: Government-document screening BEFORE language detection and proofreading
        screening = screen_document(pages, cfg)
        engines = get_proofreading_engine_status()

        if screening["status"] == "rejected":
            language = {
                "language_code": None,
                "language_name": None,
                "confidence": None,
                "source": None,
                "needs_review": False,
                "supported": False,
                "message": "Language detection skipped because the document did not pass format screening.",
            }
            proc_status = "screened_rejected"
        elif screening["status"] == "uncertain":
            language = {
                "language_code": None,
                "language_name": None,
                "confidence": None,
                "source": None,
                "needs_review": True,
                "supported": False,
                "message": "Language detection paused until format screening is resolved.",
            }
            proc_status = "screened_uncertain"
        else:
            # STEP 2: Detect Telugu ONLY after screening accepts
            language = detect_telugu_language(pages)
            if ocr_review_required:
                # Hold proofreading until the reviewer inspects uncertain OCR output
                proc_status = "ocr_review_pending"
            elif language["supported"] and language["language_code"] in ("te", "en"):
                # STEP 3: Generate ONLY available deterministic formatting/punctuation suggestions
                for page in pages:
                    if page.processing_status == "ready" and page.extracted_text:
                        pg_lang = language.get("page_languages", {}).get(
                            str(page.page_number), language["language_code"]
                        )
                        if pg_lang == "mixed":
                            pg_lang = language["language_code"]
                        page.suggestions = generate_available_suggestions(
                            doc_id, page, pg_lang, app_store.new_id
                        )
                any_unavailable = any(p.processing_status != "ready" for p in pages)
                proc_status = "partial" if any_unavailable else "ready"
            else:
                proc_status = "unsupported_language"

        doc = DocumentRecord(
            id=doc_id,
            session_id=session_id,
            original_filename=filename,
            file_size_bytes=len(raw_bytes),
            sha256=compute_sha256(raw_bytes),
            page_count=page_count,
            doc_dir=doc_dir,
            source_pdf_path=source_pdf,
            processing_status=proc_status,
            screening=screening,
            language=language,
            proofreading_engines=engines,
            ocr_status=ocr_status_payload,
            pages=pages,
            ocr_pdf_path=ocr_pdf_path,
            ocr_review_required=ocr_review_required,
        )
        app_store.put(doc, cfg.temp_ttl_minutes)

        res = JSONResponse(
            status_code=status.HTTP_201_CREATED,
            content=_serialize_document_summary(doc),
        )
        if is_new_session:
            _set_session_cookie(res, session_id, cfg)
        res.headers["Cache-Control"] = "no-store"
        return res

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str, request: Request) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "not_found", "message": "Temporary document not found or expired."},
            )
        res = JSONResponse(content=_serialize_document_summary(doc))
        res.headers["Cache-Control"] = "no-store"
        return res

    @app.get("/api/documents/{doc_id}/pages/{page_number}")
    def get_document_page(doc_id: str, page_number: int, request: Request) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "not_found", "message": "Temporary document not found or expired."},
            )
        if doc.screening["status"] != "accepted":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "screening_incomplete",
                    "message": "Proofreading view is unavailable for rejected or uncertain documents.",
                },
            )
        page = next((p for p in doc.pages if p.page_number == page_number), None)
        if page is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"code": "page_not_found", "message": "Page not found."},
            )
        reviewed = rebuild_reviewed_text(page)
        payload = {
            "document_id": doc.id,
            "page_number": page.page_number,
            "page_count": doc.page_count,
            "extracted_text": page.extracted_text,
            "reviewed_text": reviewed,
            "extraction_method": page.extraction_method,
            "ocr_language": page.ocr_language,
            "ocr_confidence": page.ocr_confidence,
            "needs_review": page.needs_review,
            "ocr_note": page.ocr_note,
            "width_pt": page.width_pt,
            "height_pt": page.height_pt,
            "rotation": page.rotation,
            "processing_status": page.processing_status,
            "image_url": f"/api/documents/{doc.id}/pages/{page.page_number}/image",
            "words": page.words,
            "suggestions": [_serialize_suggestion(s) for s in page.suggestions],
        }
        res = JSONResponse(content=payload)
        res.headers["Cache-Control"] = "no-store"
        return res

    @app.get("/api/documents/{doc_id}/ocr-pdf")
    def download_ocr_pdf(doc_id: str, request: Request) -> Response:
        """Stream temporary OCRmyPDF searchable PDF artifact (original PDF stays untouched)."""
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        if doc.ocr_pdf_path is None or not doc.ocr_pdf_path.is_file():
            raise HTTPException(
                status_code=404,
                detail={"code": "ocr_pdf_unavailable", "message": "No temporary OCR PDF exists for this document."},
            )
        stem = Path(doc.original_filename).stem
        safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in stem).strip("_") or "document"
        return Response(
            content=doc.ocr_pdf_path.read_bytes(),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_name}_ocr_review.pdf"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/documents/{doc_id}/confirm-ocr")
    def confirm_ocr_and_check(doc_id: str, request: Request) -> JSONResponse:
        """Let reviewer confirm OCR text before running available proofreading checks."""
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        if doc.screening["status"] != "accepted":
            raise HTTPException(
                status_code=409,
                detail={"code": "screening_incomplete", "message": "Screening must pass before proofreading."},
            )

        doc.ocr_confirmed = True
        doc.ocr_confirmed_at = time.time()
        doc.language = detect_telugu_language(doc.pages)

        if doc.language["supported"] and doc.language["language_code"] in ("te", "en"):
            for page in doc.pages:
                if page.processing_status == "ready" and page.extracted_text and not page.suggestions:
                    pg_lang = doc.language.get("page_languages", {}).get(
                        str(page.page_number), doc.language["language_code"]
                    )
                    if pg_lang == "mixed":
                        pg_lang = doc.language["language_code"]
                    page.suggestions = generate_available_suggestions(
                        doc.id, page, pg_lang, app_store.new_id
                    )
            any_unavailable = any(p.processing_status != "ready" for p in doc.pages)
            doc.processing_status = "partial" if any_unavailable else "ready"
        else:
            doc.processing_status = "unsupported_language"

        return JSONResponse(
            content=_serialize_document_summary(doc),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/documents/{doc_id}/pages/{page_number}/image")
    def get_page_image(doc_id: str, page_number: int, request: Request) -> FileResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        page = next((p for p in doc.pages if p.page_number == page_number), None)
        if page is None or page.image_path is None or not page.image_path.is_file():
            raise HTTPException(status_code=404, detail={"code": "image_not_found"})
        return FileResponse(
            path=str(page.image_path),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/documents/{doc_id}/request-review")
    def request_human_review(doc_id: str, request: Request) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "not_found", "message": "Temporary document not found or expired."},
            )
        if doc.screening["status"] != "uncertain":
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "invalid_state",
                    "message": "Human review requests apply only to uncertain screening results.",
                },
            )
        doc.human_review_requested = True
        doc.human_review_requested_at = time.time()
        return JSONResponse(
            content={
                "document_id": doc.id,
                "human_review_requested": True,
                "human_review_requested_at": _epoch_to_iso(doc.human_review_requested_at),
                "message": (
                    "Review request recorded for this session. Please share your reference copy "
                    "directly with your department administrator — ClearDoc does not store or "
                    "transmit files automatically."
                ),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.patch("/api/documents/{doc_id}/suggestions/{suggestion_id}")
    def decide_suggestion(
        doc_id: str,
        suggestion_id: str,
        body: SuggestionDecisionRequest,
        request: Request,
    ) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})

        # Find target suggestion & page
        target_page = None
        target_s = None
        for p in doc.pages:
            for s in p.suggestions:
                if s.id == suggestion_id:
                    target_page = p
                    target_s = s
                    break
            if target_s is not None:
                break

        if target_page is None or target_s is None:
            raise HTTPException(status_code=404, detail={"code": "suggestion_not_found"})

        # Idempotency check on request_id
        existing_evt = doc.review_events.get(body.request_id)
        if existing_evt is not None:
            if existing_evt.suggestion_id == suggestion_id and existing_evt.action == body.action:
                return JSONResponse(
                    content={
                        "suggestion": _serialize_suggestion(target_s),
                        "reviewed_text": rebuild_reviewed_text(target_page),
                        "idempotent_replay": True,
                    },
                    headers={"Cache-Control": "no-store"},
                )
            raise HTTPException(
                status_code=409,
                detail={"code": "request_id_conflict", "message": "request_id already used."},
            )

        if body.action == "edit" and body.new_text is None:
            raise HTTPException(
                status_code=400,
                detail={"code": "new_text_required", "message": "Edit action requires new_text."},
            )

        # Reject overlapping accepted/edited offsets with HTTP 409
        if body.action in ("accept", "edit"):
            for other in target_page.suggestions:
                if other.id == target_s.id:
                    continue
                if other.decision not in ("accepted", "edited"):
                    continue
                if not (
                    target_s.end_offset <= other.start_offset
                    or target_s.start_offset >= other.end_offset
                ):
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "offset_overlap",
                            "message": "Another accepted or edited suggestion overlaps this text span.",
                        },
                    )

        prev_text = target_s.final_text if target_s.final_text is not None else target_s.original_text
        if body.action == "accept":
            target_s.decision = "accepted"
            target_s.final_text = target_s.proposed_correction
            event_new_text = None
        elif body.action == "edit":
            target_s.decision = "edited"
            target_s.final_text = body.new_text
            event_new_text = body.new_text
        else:
            target_s.decision = "dismissed"
            target_s.final_text = None
            event_new_text = None

        now = time.time()
        target_s.reviewed_at = now
        target_page.reviewed_text = None  # invalidate cached assembled text
        doc.review_events[body.request_id] = ReviewEventRecord(
            id=app_store.new_id(),
            suggestion_id=target_s.id,
            request_id=body.request_id,
            action=body.action,
            previous_text=prev_text,
            new_text=event_new_text,
            created_at=now,
        )

        return JSONResponse(
            content={
                "suggestion": _serialize_suggestion(target_s),
                "reviewed_text": rebuild_reviewed_text(target_page),
                "idempotent_replay": False,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/documents/{doc_id}/exports")
    def create_export(
        doc_id: str,
        body: ExportRequest,
        request: Request,
        cfg: Settings = Depends(get_settings),
    ) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "not_found", "message": "Temporary document not found or expired."},
            )
        if doc.screening["status"] != "accepted":
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "screening_incomplete",
                    "message": "Exports are available only for documents that passed format screening.",
                },
            )
        export_id = app_store.new_id()
        try:
            exp = build_export(doc, body.format, cfg, export_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail={"code": "export_unavailable", "message": str(exc)},
            ) from exc
        doc.exports[exp.id] = exp
        return JSONResponse(
            status_code=201,
            content={
                "id": exp.id,
                "format": exp.format,
                "filename": exp.filename,
                "download_url": f"/api/documents/{doc.id}/exports/{exp.id}/download",
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/documents/{doc_id}/exports/{export_id}/download")
    def download_export(
        doc_id: str,
        export_id: str,
        request: Request,
        delete_after: bool = Query(default=False),
    ) -> Response:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        doc = app_store.get(doc_id, session_id)
        if doc is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        exp = doc.exports.get(export_id)
        if exp is None or not exp.file_path.is_file():
            raise HTTPException(status_code=404, detail={"code": "export_not_found"})

        content = exp.file_path.read_bytes()
        filename = exp.filename
        media_type = exp.media_type

        if delete_after:
            app_store.delete_document(doc_id, session_id)

        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, request: Request) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        deleted = app_store.delete_document(doc_id, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        return JSONResponse(
            content={"deleted": True, "document_id": doc_id},
            headers={"Cache-Control": "no-store"},
        )

    @app.delete("/api/session")
    def clear_session(request: Request, cfg: Settings = Depends(get_settings)) -> JSONResponse:
        session_id = request.cookies.get(SESSION_COOKIE_NAME) or ""
        count = app_store.clear_session(session_id) if session_id else 0
        res = JSONResponse(
            content={"cleared": True, "deleted_documents": count},
            headers={"Cache-Control": "no-store"},
        )
        res.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/",
            httponly=True,
            secure=cfg.cookie_secure,
            samesite="lax",
        )
        return res

    # Serve built Vite SPA when deployed as a single full-stack container
    frontend_dist_env = os.getenv("CLEARDOC_FRONTEND_DIST", "").strip()
    frontend_dist = (
        Path(frontend_dist_env)
        if frontend_dist_env
        else (Path(__file__).resolve().parent.parent.parent / "frontend" / "dist")
    )
    if frontend_dist.is_dir() and (frontend_dist / "index.html").is_file():
        dist_root = frontend_dist.resolve()

        @app.get("/", include_in_schema=False)
        def serve_spa_index() -> FileResponse:
            return FileResponse(dist_root / "index.html")

        @app.exception_handler(404)
        async def serve_spa_fallback(request: Request, exc: Any) -> Response:
            path = request.url.path
            if (
                request.method in ("GET", "HEAD")
                and path != "/api"
                and not path.startswith("/api/")
            ):
                rel = path.lstrip("/")
                if rel:
                    candidate = (dist_root / rel).resolve()
                    if candidate.is_relative_to(dist_root) and candidate.is_file():
                        return FileResponse(candidate)
                return FileResponse(dist_root / "index.html")
            return JSONResponse(
                status_code=404,
                content={"detail": getattr(exc, "detail", "Not Found")},
            )

    return app


app = create_app()
