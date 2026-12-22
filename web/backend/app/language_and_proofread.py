"""Multilingual script detection (Telugu + English active) and honest rule-based checks.

The ML proofreading workspace (`ml/`) is intentionally NOT connected yet.
Spelling, grammar, and terminology checks explicitly report `unavailable` rather
than fabricating suggestions.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from app.session_store import PageRecord, SuggestionRecord
from app.telugu_spellcheck import find_telugu_spelling_suggestions, get_spellcheck_status

MIN_LANGUAGE_CONFIDENCE = 0.80


def _count_scripts(text: str) -> tuple[int, int, int]:
    telugu_chars = 0
    other_indic_chars = 0
    latin_letters = 0
    for ch in text:
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F:
            telugu_chars += 1
        elif 0x0900 <= cp <= 0x0DFF:
            other_indic_chars += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin_letters += 1
    return telugu_chars, other_indic_chars, latin_letters


def detect_telugu_language(pages: list[PageRecord]) -> dict[str, Any]:
    """Detect primary and per-page languages across Telugu ('te') and English ('en')."""
    text = "\n".join(p.extracted_text for p in pages if p.extracted_text)
    if not text.strip():
        return {
            "language_code": None,
            "language_name": None,
            "detected_languages": [],
            "page_languages": {},
            "confidence": None,
            "source": "script_check",
            "needs_review": True,
            "supported": False,
            "message": "No extracted text is available for language detection.",
        }

    total_te, total_other, total_en = _count_scripts(text)
    total_script = total_te + total_other + total_en
    if total_script == 0:
        return {
            "language_code": None,
            "language_name": None,
            "detected_languages": [],
            "page_languages": {},
            "confidence": 0.0,
            "source": "script_check",
            "needs_review": True,
            "supported": False,
            "message": "No recognizable Telugu or English script characters were found.",
        }

    page_languages: dict[str, str] = {}
    detected_set: list[str] = []
    for p in pages:
        if not p.extracted_text.strip():
            continue
        pt, po, pe = _count_scripts(p.extracted_text)
        ptot = pt + po + pe
        if ptot == 0:
            continue
        te_share = pt / ptot
        en_share = pe / ptot
        if te_share >= 0.65:
            page_languages[str(p.page_number)] = "te"
            if "te" not in detected_set:
                detected_set.append("te")
        elif en_share >= 0.65:
            page_languages[str(p.page_number)] = "en"
            if "en" not in detected_set:
                detected_set.append("en")
        else:
            page_languages[str(p.page_number)] = "mixed"
            if pt > 0 and "te" not in detected_set:
                detected_set.append("te")
            if pe > 0 and "en" not in detected_set:
                detected_set.append("en")

    # Prioritize Telugu ('te') when present so Telugu checks/dataset status stay front and center
    if total_te > 0 and total_en > 0 and ("te" in detected_set and "en" in detected_set):
        primary_code = "te"
        primary_name = "Telugu + English"
        confidence = round((total_te + total_en) / total_script, 4)
        needs_review = confidence < MIN_LANGUAGE_CONFIDENCE or total_other > 0
        msg = (
            "Bilingual document detected: Telugu (te) and English (en). "
            "OCR and format screening are supported for both; Telugu ML proofreading dataset is planned first."
        )
        supported = True
    elif total_te > 0:
        primary_code = "te"
        primary_name = "Telugu"
        indic_total = total_te + total_other
        indic_purity = total_te / indic_total if indic_total > 0 else 0.0
        confidence = round(min(1.0, 0.7 * (total_te / total_script) + 0.3 * indic_purity), 4)
        needs_review = confidence < MIN_LANGUAGE_CONFIDENCE or total_other > 0
        msg = (
            "Telugu (te) script detected."
            if not needs_review
            else "Telugu (te) detected with mixed script or low share — please confirm."
        )
        supported = True
    elif total_en > 0:
        primary_code = "en"
        primary_name = "English"
        confidence = round(total_en / total_script, 4)
        needs_review = confidence < MIN_LANGUAGE_CONFIDENCE or total_other > 0
        msg = (
            "English (en) detected. OCR and format screening are supported; "
            "ML spelling/grammar checking is not connected yet (Telugu dataset is planned first)."
        )
        supported = True
    else:
        primary_code = None
        primary_name = None
        confidence = 0.0
        needs_review = True
        msg = (
            "Unsupported script detected. ClearDoc currently supports Telugu (te) and English (en) "
            "OCR/screening, with Telugu proofreading data prioritized first."
        )
        supported = False

    return {
        "language_code": primary_code,
        "language_name": primary_name,
        "detected_languages": detected_set,
        "page_languages": page_languages,
        "confidence": confidence,
        "source": "script_check",
        "needs_review": needs_review,
        "supported": supported,
        "message": msg,
        "script_stats": {
            "telugu_chars": total_te,
            "other_indic_chars": total_other,
            "latin_letters": total_en,
        },
    }


def _dedupe_key(
    page_number: int, start: int, end: int, issue_type: str, proposed: str
) -> str:
    raw = f"{page_number}|{start}|{end}|{issue_type}|{proposed}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _find_bbox_for_snippet(
    snippet: str, page_words: list[dict[str, Any]], page_number: int
) -> dict[str, Any] | None:
    target = snippet.strip()
    if not target or not page_words:
        return None
    for w in page_words:
        if target in w["text"] or w["text"] in target:
            return {
                "v": 1,
                "page": page_number,
                "unit": "normalized",
                "origin": "top-left",
                "rects": [
                    {
                        "x0": w["x0"],
                        "y0": w["y0"],
                        "x1": w["x1"],
                        "y1": w["y1"],
                    }
                ],
            }
    return None


def get_proofreading_engine_status() -> dict[str, Any]:
    return {
        "spelling": get_spellcheck_status(),
        "grammar": {
            "available": False,
            "engine": "ml_not_connected",
            "message": "Grammar model is not connected yet (ml/ remains separate until evaluated; Telugu dataset first).",
        },
        "terminology": {
            "available": False,
            "engine": "not_configured",
            "message": "Department terminology glossary is not configured.",
        },
        "punctuation": {
            "available": True,
            "engine": "deterministic_rules",
            "message": "Basic spacing-before-punctuation checks are active.",
        },
        "formatting": {
            "available": True,
            "engine": "deterministic_rules",
            "message": "Basic repeated-space and hidden control-character checks are active.",
        },
    }


def generate_available_suggestions(
    document_id: str,
    page: PageRecord,
    language_code: str,
    id_factory,
) -> list[SuggestionRecord]:
    """Generate ONLY real deterministic formatting/punctuation suggestions.

    Offsets are 0-based Unicode code points into untouched `page.extracted_text`.
    Never fabricates spelling or grammar corrections.
    """
    text = page.extracted_text
    if not text or language_code not in ("te", "en"):
        return []

    rules: list[tuple[re.Pattern[str], str, str, str]] = [
        (
            re.compile(r"(?<=\S)[ \t\u00a0]{2,}(?=\S)"),
            "formatting",
            " ",
            "Multiple consecutive spaces found between words.",
        ),
        (
            re.compile(r"[ \t\u00a0]+([.,;:?!])"),
            "punctuation",
            "__GROUP1__",
            "Extra space before punctuation mark.",
        ),
        (
            re.compile(r"[\u200b\u200e\u200f\ufeff]+"),
            "formatting",
            "",
            "Hidden zero-width or directional formatting character found.",
        ),
    ]

    found: list[SuggestionRecord] = []
    seen_keys: set[str] = set()
    used_spans: list[tuple[int, int]] = []

    for pattern, issue_type, replacement, explanation in rules:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(not (end <= s or start >= e) for s, e in used_spans):
                continue
            original = text[start:end]
            proposed = match.group(1) if replacement == "__GROUP1__" else replacement
            if proposed == original:
                continue
            key = _dedupe_key(page.page_number, start, end, issue_type, proposed)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            used_spans.append((start, end))
            found.append(
                SuggestionRecord(
                    id=id_factory(),
                    document_id=document_id,
                    page_number=page.page_number,
                    issue_type=issue_type,
                    original_text=original,
                    proposed_correction=proposed,
                    explanation=explanation,
                    confidence=None,
                    language_code=language_code,
                    start_offset=start,
                    end_offset=end,
                    bounding_boxes=_find_bbox_for_snippet(
                        text[max(0, start - 6) : min(len(text), end + 6)],
                        page.words,
                        page.page_number,
                    ),
                    dedupe_key=key,
                    source_engine="deterministic_rules",
                )
            )

    found.sort(key=lambda s: (s.start_offset, s.id))

    # Add baseline Telugu dictionary spell-check suggestions (non-overlapping spans only)
    if language_code == "te":
        for item in find_telugu_spelling_suggestions(text):
            start, end = item["start"], item["end"]
            if any(not (end <= s or start >= e) for s, e in used_spans):
                continue
            key = _dedupe_key(page.page_number, start, end, "spelling", item["proposed"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            used_spans.append((start, end))
            found.append(
                SuggestionRecord(
                    id=id_factory(),
                    document_id=document_id,
                    page_number=page.page_number,
                    issue_type="spelling",
                    original_text=item["original"],
                    proposed_correction=item["proposed"],
                    explanation=item["explanation"],
                    confidence=None,
                    language_code="te",
                    start_offset=start,
                    end_offset=end,
                    bounding_boxes=_find_bbox_for_snippet(
                        item["original"], page.words, page.page_number
                    ),
                    dedupe_key=key,
                    source_engine="hunspell_te_dictionary",
                )
            )
        found.sort(key=lambda s: (s.start_offset, s.id))

    return found


def rebuild_reviewed_text(page: PageRecord) -> str:
    """Apply accepted and edited suggestions from the end backwards so offsets stay valid."""
    active = [
        s
        for s in page.suggestions
        if s.decision in ("accepted", "edited") and s.final_text is not None
    ]
    active.sort(key=lambda s: s.start_offset, reverse=True)
    text = page.extracted_text
    for s in active:
        text = text[: s.start_offset] + (s.final_text or "") + text[s.end_offset :]
    return text
