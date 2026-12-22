"""Temporary export builder for reviewed Telugu documents (.txt and optional .pdf)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF

from app.config import Settings
from app.language_and_proofread import rebuild_reviewed_text
from app.session_store import DocumentRecord, ExportRecord


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in stem).strip("_")
    return cleaned[:80] or "cleardoc_document"


def build_export(
    doc: DocumentRecord,
    export_format: str,
    settings: Settings,
    export_id: str,
) -> ExportRecord:
    stem = _safe_stem(doc.original_filename)
    page_texts: list[tuple[int, str]] = []
    for page in doc.pages:
        rebuilt = rebuild_reviewed_text(page)
        page.reviewed_text = rebuilt
        page_texts.append((page.page_number, rebuilt))

    if export_format == "txt":
        out_name = f"{stem}_reviewed.txt"
        out_path = doc.doc_dir / f"export_{export_id}.txt"
        chunks = [f"--- Page {pnum} ---\n{text}" for pnum, text in page_texts]
        out_path.write_text("\n\n".join(chunks), encoding="utf-8")
        return ExportRecord(
            id=export_id,
            document_id=doc.id,
            format="txt",
            filename=out_name,
            file_path=out_path,
            media_type="text/plain; charset=utf-8",
            created_at=doc.created_at,
        )

    if export_format == "pdf":
        font_path = settings.resolved_telugu_font
        if font_path is None:
            raise ValueError(
                "No Telugu-capable font is configured on this server for PDF export. "
                "Set CLEARDOC_TELUGU_FONT_PATH or export as UTF-8 .txt."
            )

        out_name = f"{stem}_reviewed.pdf"
        out_path = doc.doc_dir / f"export_{export_id}.pdf"

        out_doc = pymupdf.open()
        margin = 40.0
        for pnum, text in page_texts:
            pdf_page = out_doc.new_page(width=595.28, height=841.89)  # A4
            pdf_page.insert_font(fontname="ClearDocTe", fontfile=str(font_path))
            pdf_page.insert_text(
                (margin, 28.0),
                f"Page {pnum}",
                fontname="ClearDocTe",
                fontsize=9,
                color=(0.24, 0.29, 0.22),
            )
            rect = pymupdf.Rect(margin, 44.0, 595.28 - margin, 841.89 - margin)
            # Uses insert_textbox to preserve exact Telugu Unicode code points.
            rc = pdf_page.insert_textbox(
                rect,
                text,
                fontname="ClearDocTe",
                fontsize=11.5,
                lineheight=1.45,
                color=(0.09, 0.12, 0.07),
            )
            if rc < 0:
                # Overflow fallback: spill onto extra line-wrapped continuation pages
                lines = text.splitlines()
                chunk: list[str] = []
                for line in lines:
                    chunk.append(line)
                    if len(chunk) >= 38:
                        pdf_page = out_doc.new_page(width=595.28, height=841.89)
                        pdf_page.insert_font(fontname="ClearDocTe", fontfile=str(font_path))
                        pdf_page.insert_textbox(
                            rect, "\n".join(chunk), fontname="ClearDocTe", fontsize=11.0
                        )
                        chunk = []
                if chunk:
                    pdf_page = out_doc.new_page(width=595.28, height=841.89)
                    pdf_page.insert_font(fontname="ClearDocTe", fontfile=str(font_path))
                    pdf_page.insert_textbox(
                        rect, "\n".join(chunk), fontname="ClearDocTe", fontsize=11.0
                    )

        out_doc.save(str(out_path))
        out_doc.close()

        return ExportRecord(
            id=export_id,
            document_id=doc.id,
            format="pdf",
            filename=out_name,
            file_path=out_path,
            media_type="application/pdf",
            created_at=doc.created_at,
        )

    raise ValueError(f"Unsupported export format: {export_format}")


def get_export_capabilities(settings: Settings) -> dict[str, Any]:
    font_path = settings.resolved_telugu_font
    return {
        "txt": {"available": True, "label": "UTF-8 Plain Text (.txt)"},
        "pdf": {
            "available": font_path is not None,
            "label": "PDF Document (.pdf)",
            "font_configured": font_path.name if font_path else None,
            "reason": (
                "Draft Telugu PDF export preserves Unicode text; for complex-script "
                "official print shaping, verify output or export UTF-8 .txt."
                if font_path
                else "No Telugu font found. Set CLEARDOC_TELUGU_FONT_PATH to enable PDF export."
            ),
        },
    }
