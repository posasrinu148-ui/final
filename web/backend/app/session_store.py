"""Temporary session-only document storage with safe deletion and TTL cleanup.

No user accounts, no persistent history, and no database persistence of document text.
Each browser session receives a random opaque cookie ID strictly to isolate its
temporary uploaded PDF and generated export files from other visitors.
"""

from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any


@dataclass
class SuggestionRecord:
    id: str
    document_id: str
    page_number: int
    issue_type: str  # spelling | grammar | punctuation | terminology | formatting
    original_text: str
    proposed_correction: str
    explanation: str
    confidence: float | None
    language_code: str
    start_offset: int
    end_offset: int
    bounding_boxes: dict[str, Any] | None
    dedupe_key: str
    decision: str = "pending"  # pending | accepted | edited | dismissed
    final_text: str | None = None
    reviewed_at: float | None = None
    source_engine: str = "rule_formatting"


@dataclass
class ReviewEventRecord:
    id: str
    suggestion_id: str
    request_id: str
    action: str  # accept | edit | dismiss
    previous_text: str | None
    new_text: str | None
    created_at: float


@dataclass
class PageRecord:
    page_number: int
    extracted_text: str
    reviewed_text: str | None
    extraction_method: str  # embedded_text | ocr | unavailable
    ocr_confidence: float | None
    needs_review: bool
    width_pt: float
    height_pt: float
    rotation: int
    processing_status: str  # ready | unavailable | failed
    image_path: Path | None
    words: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[SuggestionRecord] = field(default_factory=list)
    ocr_note: str | None = None
    ocr_language: str | None = None


@dataclass
class ExportRecord:
    id: str
    document_id: str
    format: str  # txt | pdf
    filename: str
    file_path: Path
    media_type: str
    created_at: float


@dataclass
class DocumentRecord:
    id: str
    session_id: str
    original_filename: str
    file_size_bytes: int
    sha256: str
    page_count: int
    doc_dir: Path
    source_pdf_path: Path
    processing_status: str
    screening: dict[str, Any]
    language: dict[str, Any]
    proofreading_engines: dict[str, Any]
    ocr_status: dict[str, Any]
    pages: list[PageRecord] = field(default_factory=list)
    review_events: dict[str, ReviewEventRecord] = field(default_factory=dict)  # by request_id
    exports: dict[str, ExportRecord] = field(default_factory=dict)
    ocr_pdf_path: Path | None = None
    ocr_review_required: bool = False
    ocr_confirmed: bool = False
    ocr_confirmed_at: float | None = None
    human_review_requested: bool = False
    human_review_requested_at: float | None = None
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=False)


class EphemeralSessionStore:
    """Thread-safe temporary store that deletes disk files before dropping metadata."""

    def __init__(self, temp_root: Path) -> None:
        self._temp_root = temp_root
        self._lock = Lock()
        self._docs: dict[str, DocumentRecord] = {}

    @property
    def temp_root(self) -> Path:
        return self._temp_root

    def create_doc_dir(self, session_id: str, doc_id: str) -> Path:
        doc_dir = self._temp_root / session_id / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        return doc_dir

    def put(self, doc: DocumentRecord, ttl_minutes: int) -> None:
        doc.expires_at = time.time() + (ttl_minutes * 60)
        with self._lock:
            self._docs[doc.id] = doc

    def get(self, doc_id: str, session_id: str) -> DocumentRecord | None:
        self.cleanup_expired()
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is None or doc.session_id != session_id:
                return None
            return doc

    def list_session_doc_ids(self, session_id: str) -> list[str]:
        with self._lock:
            return [d.id for d in self._docs.values() if d.session_id == session_id]

    def delete_document(self, doc_id: str, session_id: str) -> bool:
        with self._lock:
            doc = self._docs.get(doc_id)
            if doc is None or doc.session_id != session_id:
                return False
            # Safe deletion: remove files from disk first, then drop metadata.
            self._remove_doc_files(doc)
            del self._docs[doc_id]
            return True

    def clear_session(self, session_id: str) -> int:
        deleted = 0
        with self._lock:
            to_delete = [d for d in self._docs.values() if d.session_id == session_id]
            for doc in to_delete:
                self._remove_doc_files(doc)
                del self._docs[doc.id]
                deleted += 1
            session_dir = self._temp_root / session_id
            if session_dir.exists():
                _safe_rmtree(session_dir)
        return deleted

    def cleanup_expired(self) -> int:
        now = time.time()
        removed = 0
        with self._lock:
            expired = [d for d in self._docs.values() if d.expires_at <= now]
            for doc in expired:
                self._remove_doc_files(doc)
                del self._docs[doc.id]
                removed += 1
        return removed

    def wipe_all(self) -> None:
        with self._lock:
            for doc in list(self._docs.values()):
                self._remove_doc_files(doc)
            self._docs.clear()
            if self._temp_root.exists():
                _safe_rmtree(self._temp_root)

    def _remove_doc_files(self, doc: DocumentRecord) -> None:
        try:
            _safe_rmtree(doc.doc_dir)
        except OSError:
            # Best-effort retry for Windows file locks; never crash cleanup loop.
            shutil.rmtree(doc.doc_dir, ignore_errors=True)
        session_dir = doc.doc_dir.parent
        try:
            if session_dir.exists() and not any(session_dir.iterdir()):
                session_dir.rmdir()
        except OSError:
            pass

    @staticmethod
    def new_id() -> str:
        return str(uuid.uuid4())
