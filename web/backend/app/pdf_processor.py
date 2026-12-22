"""PDF validation, embedded-text extraction, page rendering, and OCRmyPDF + Tesseract OCR.

Leaves `source.pdf` completely unchanged. When any page has little or no usable embedded
text, runs `ocr_service` (OCRmyPDF + Tesseract `tel`) to build a temporary searchable PDF
artifact (`ocr_searchable.pdf`) and extracts word bounding boxes + OCR confidence (0..1).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF

from app.config import Settings
from app.ocr_service import (
    LOW_OCR_CONFIDENCE_THRESHOLD,
    OcrCapability,
    check_ocr_capability,
    run_best_language_ocr_on_image,
    run_ocrmypdf_searchable,
)
from app.session_store import PageRecord


def validate_pdf_bytes(data: bytes, max_bytes: int | None) -> tuple[bool, str | None]:
    if not data:
        return False, "Uploaded file is empty."
    if max_bytes is not None and len(data) > max_bytes:
        return False, f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit."
    if not data.startswith(b"%PDF-"):
        return False, "Only valid PDF files (%PDF-) are accepted."
    return True, None


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_rotation(raw_rotation: int) -> int:
    normalized = raw_rotation % 360
    return normalized if normalized in (0, 90, 180, 270) else 0


def _extract_pymupdf_words(page: pymupdf.Page) -> list[dict[str, Any]]:
    rect = page.rect
    rot_matrix = page.rotation_matrix
    pw = float(rect.width) if rect.width > 0 else 1.0
    ph = float(rect.height) if rect.height > 0 else 1.0
    words_out: list[dict[str, Any]] = []
    for w in page.get_text("words"):
        wx0, wy0, wx1, wy1, wtext = w[0], w[1], w[2], w[3], w[4]
        if not wtext:
            continue
        transformed = pymupdf.Rect(wx0, wy0, wx1, wy1) * rot_matrix
        words_out.append(
            {
                "text": wtext,
                "confidence": None,
                "x0": round(max(0.0, min(1.0, transformed.x0 / pw)), 4),
                "y0": round(max(0.0, min(1.0, transformed.y0 / ph)), 4),
                "x1": round(max(0.0, min(1.0, transformed.x1 / pw)), 4),
                "y1": round(max(0.0, min(1.0, transformed.y1 / ph)), 4),
            }
        )
    return words_out


def _detect_corrupted_text_encoding(raw_text: str) -> bool:
    """Detect broken CIDFont/legacy ToUnicode maps (e.g. Telugu mixed with Latin-Ext/Syriac mojibake)."""
    if not raw_text or len(raw_text.strip()) < 20:
        return False
    telugu_chars = 0
    mojibake_chars = 0
    for ch in raw_text:
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F:
            telugu_chars += 1
        elif (
            0x0100 <= cp <= 0x024F  # Latin Extended-A/B (Į, Ħ, ĺ, Ĳ, Ĵ...)
            or 0x0250 <= cp <= 0x02AF  # IPA extensions
            or 0x0600 <= cp <= 0x08FF  # Arabic/Syriac/Thaana/NKo/Mandaic noise
            or cp == 0xFFFD  # replacement character
        ):
            mojibake_chars += 1
    total = telugu_chars + mojibake_chars
    if total == 0:
        return False
    # If Telugu script is present alongside >=10% garbled Latin-Ext/Syriac/replacement chars,
    # the PDF's embedded text layer cannot be trusted and should be routed to OCR.
    return telugu_chars >= 10 and (mojibake_chars / total) >= 0.10


def extract_pdf_pages(
    source_pdf_path: Path,
    doc_dir: Path,
    settings: Settings,
) -> tuple[int, list[PageRecord], OcrCapability, Path | None, bool, str | None]:
    """Return (page_count, pages, ocr_cap, ocr_pdf_path, ocr_review_required, ocr_error)."""
    ocr_cap = check_ocr_capability(settings)
    pages: list[PageRecord] = []
    scanned_page_indices: list[int] = []
    force_ocr_needed = False

    with pymupdf.open(source_pdf_path) as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if doc.page_count < 1:
            raise ValueError("PDF contains no pages.")
        if doc.page_count > settings.max_pages:
            raise ValueError(f"PDF exceeds the {settings.max_pages}-page limit.")

        page_count = doc.page_count

        for idx, page in enumerate(doc):
            page_number = idx + 1
            rect = page.rect
            rotation = _normalize_rotation(page.rotation)

            # Render PNG image for visual screening, OCR TSV, and frontend preview
            pix = page.get_pixmap(dpi=150, alpha=False)
            image_path = doc_dir / f"page_{page_number}.png"
            pix.save(str(image_path))

            # Untouched embedded selectable text
            raw_text = page.get_text("text") or ""
            is_corrupted_encoding = _detect_corrupted_text_encoding(raw_text)
            usable_embedded = (
                len(raw_text.strip()) >= settings.ocr_min_chars and not is_corrupted_encoding
            )

            if is_corrupted_encoding:
                force_ocr_needed = True

            if usable_embedded:
                pages.append(
                    PageRecord(
                        page_number=page_number,
                        extracted_text=raw_text,
                        reviewed_text=None,
                        extraction_method="embedded_text",
                        ocr_confidence=None,
                        needs_review=False,
                        width_pt=round(float(rect.width), 2),
                        height_pt=round(float(rect.height), 2),
                        rotation=rotation,
                        processing_status="ready",
                        image_path=image_path,
                        words=_extract_pymupdf_words(page),
                    )
                )
            else:
                scanned_page_indices.append(idx)
                unavailable_note = (
                    (
                        "Embedded text layer appears corrupted (broken font Unicode mapping / "
                        "mojibake). Install Tesseract 64-bit so ClearDoc can re-OCR this page."
                    )
                    if is_corrupted_encoding and not ocr_cap.available
                    else (ocr_cap.reason if not ocr_cap.available else None)
                )
                pages.append(
                    PageRecord(
                        page_number=page_number,
                        # Do NOT feed corrupted mojibake into screening/proofreading as real text
                        extracted_text="" if is_corrupted_encoding else raw_text,
                        reviewed_text=None,
                        extraction_method="unavailable",
                        ocr_confidence=None,
                        needs_review=True,
                        width_pt=round(float(rect.width), 2),
                        height_pt=round(float(rect.height), 2),
                        rotation=rotation,
                        processing_status="unavailable",
                        image_path=image_path,
                        words=[],
                        ocr_note=unavailable_note,
                    )
                )

    ocr_pdf_path: Path | None = None
    ocr_review_required = False
    ocr_error: str | None = None

    if scanned_page_indices and ocr_cap.available:
        # 1. Produce temporary searchable PDF via OCRmyPDF without altering source.pdf
        candidate_pdf = doc_dir / "ocr_searchable.pdf"
        ok, err = run_ocrmypdf_searchable(
            source_pdf_path,
            candidate_pdf,
            settings,
            force_ocr=force_ocr_needed,
            languages=ocr_cap.available_languages,
        )
        if ok:
            ocr_pdf_path = candidate_pdf
        else:
            ocr_error = err

        # 2. Extract word positions, bounding boxes, and 0..1 confidence per scanned page
        ocr_doc = pymupdf.open(ocr_pdf_path) if ocr_pdf_path else None
        try:
            for idx in scanned_page_indices:
                page_rec = pages[idx]
                if page_rec.image_path:
                    tsv_text, ocr_conf, tsv_words, chosen_lang = run_best_language_ocr_on_image(
                        page_rec.image_path, settings, ocr_cap.available_languages
                    )
                else:
                    tsv_text, ocr_conf, tsv_words, chosen_lang = "", None, [], "tel"
                layer_text = ""
                if ocr_doc is not None and idx < ocr_doc.page_count:
                    layer_text = ocr_doc[idx].get_text("text") or ""

                # Prefer clean word-grouped Tesseract TSV text over OCRmyPDF's invisible
                # glyph-spaced text layer (which can split Indic syllables with spaces).
                final_text = tsv_text if tsv_text.strip() else layer_text
                if final_text.strip():
                    page_rec.extracted_text = final_text
                    page_rec.extraction_method = "ocr"
                    page_rec.ocr_confidence = ocr_conf
                    page_rec.ocr_language = chosen_lang
                    page_rec.words = tsv_words
                    low_conf = ocr_conf is None or ocr_conf < LOW_OCR_CONFIDENCE_THRESHOLD
                    page_rec.needs_review = low_conf
                    page_rec.processing_status = "ready"
                    page_rec.ocr_note = (
                        f"Uncertain OCR confidence ({int(ocr_conf * 100)}%, {chosen_lang}) — inspect against "
                        "the scanned image before treating text as document errors."
                        if (ocr_conf is not None and low_conf)
                        else (
                            f"OCR confidence unavailable ({chosen_lang}) — inspect against the scanned image "
                            "before proofreading."
                            if ocr_conf is None
                            else f"OCR completed ({chosen_lang}) — inspect the recognized text before proofreading."
                        )
                    )
                    ocr_review_required = True
                else:
                    page_rec.extraction_method = "ocr"
                    page_rec.processing_status = "failed"
                    page_rec.needs_review = True
                    page_rec.ocr_note = (
                        ocr_error
                        or "OCR ran on this page but no readable Telugu text was recognized."
                    )
        finally:
            if ocr_doc is not None:
                ocr_doc.close()

    return page_count, pages, ocr_cap, ocr_pdf_path, ocr_review_required, ocr_error
