"""Configurable government-document format screening (NOT authenticity verification).

Combines text-based evidence (header/department name, document/memo/order ID pattern)
and visual evidence (optional reference logo match, basic ink-stamp/seal appearance
heuristic). Never accepts a document on a single signal alone, and never claims legal
or official authenticity without an authoritative registry connection.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from app.config import Settings
from app.session_store import PageRecord

REJECTED_MESSAGE = (
    "This document doesn’t appear to match the government document formats supported by "
    "ClearDoc. Please upload an eligible government document."
)
UNCERTAIN_MESSAGE = (
    "We couldn’t confirm that this document matches a supported government format. "
    "Check the file or ask your department administrator for help."
)
ACCEPTED_ESTIMATE_MESSAGE = (
    "This document appears to match supported government document formatting "
    "(format screening estimate — not legal or authenticity verification)."
)

DEFAULT_HEADER_TERMS: tuple[str, ...] = (
    "government",
    "govt",
    "department",
    "dept.",
    "ministry",
    "secretariat",
    "directorate",
    "collectorate",
    "collector",
    "district magistrate",
    "revenue divisional officer",
    "commission",
    "office of",
    "ప్రభుత్వం",
    "ప్రభుత్వ",
    "శాఖ",
    "కార్యాలయం",
    "కమిషన్",
    "కలెక్టరు",
    "ఉత్తర్వు",
    "ప్రకటన",
)

DEFAULT_ID_PATTERNS: tuple[dict[str, str], ...] = (
    {
        "label": "G.O. reference format",
        "regex": r"\bG\.?\s*O\.?\s*(?:Ms|Rt|P)\.?\s*No\.?\s*\d+",
    },
    {
        "label": "Memo / Letter / Proceedings / Rc. reference format",
        "regex": r"\b(?:Memo|Lr|Proc|Rc|Circular|Notification)\.?\s*No\.?\s*[A-Za-z0-9/\-]+",
    },
    {
        "label": "Telugu order / notification / memo number format",
        "regex": r"(?:ఉత్తర్వు|నోటిఫికేషన్|మెమో|సూచన|ప్రకటన)\s*(?:నం\.?|సంఖ్య)\s*[:\-]?\s*[0-9A-Za-z/\-]+",
    },
)


@dataclass(frozen=True)
class ScreeningConfig:
    reference_mode: str  # estimate_only | department_configured
    config_name: str
    header_terms: tuple[str, ...]
    id_patterns: tuple[dict[str, str], ...]
    authorized_logo_files: tuple[str, ...]


def load_screening_config(settings: Settings) -> ScreeningConfig:
    if settings.screening_config_path:
        cfg_path = Path(settings.screening_config_path)
        if cfg_path.is_file():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            terms = tuple(str(t).strip() for t in raw.get("header_terms", []) if str(t).strip())
            patterns = tuple(
                {"label": str(p.get("label", "ID pattern")), "regex": str(p["regex"])}
                for p in raw.get("id_patterns", [])
                if p.get("regex")
            )
            logos = tuple(str(x).strip() for x in raw.get("authorized_logo_files", []) if str(x).strip())
            mode = (
                "department_configured"
                if str(raw.get("reference_mode", "")).strip() == "department_configured"
                else "estimate_only"
            )
            return ScreeningConfig(
                reference_mode=mode,
                config_name=str(raw.get("config_name") or cfg_path.name),
                header_terms=terms or DEFAULT_HEADER_TERMS,
                id_patterns=patterns or DEFAULT_ID_PATTERNS,
                authorized_logo_files=logos,
            )

    return ScreeningConfig(
        reference_mode="estimate_only",
        config_name="Default generic format template (unverified)",
        header_terms=DEFAULT_HEADER_TERMS,
        id_patterns=DEFAULT_ID_PATTERNS,
        authorized_logo_files=(),
    )


def _list_logo_refs(settings: Settings, config: ScreeningConfig) -> list[Path]:
    if not settings.logo_ref_dir:
        return []
    ref_dir = Path(settings.logo_ref_dir)
    if not ref_dir.is_dir():
        return []
    allowed_ext = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if config.authorized_logo_files:
        return [
            ref_dir / name
            for name in config.authorized_logo_files
            if (ref_dir / name).is_file() and (ref_dir / name).suffix.lower() in allowed_ext
        ]
    return [p for p in ref_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed_ext]


def _check_header_department(pages: list[PageRecord], config: ScreeningConfig) -> dict[str, Any]:
    if not pages or not any(p.extracted_text.strip() for p in pages):
        return {
            "id": "header_department",
            "label": "Header / department name",
            "category": "text",
            "status": "unavailable",
            "matched": False,
            "score": None,
            "explanation": "No selectable or OCR text is available to inspect the document header.",
        }

    # Inspect header region across all pages (handles bilingual packets where
    # page 1 is a cover letter and page 2/3 carries the official form header).
    matched_terms: set[str] = set()
    matched_pages: list[int] = []
    for p in pages:
        sample = p.extracted_text[:1800].lower()
        if not sample:
            continue
        page_hits = [term for term in config.header_terms if term.lower() in sample]
        if page_hits:
            matched_pages.append(p.page_number)
            matched_terms.update(page_hits)

    matched = len(matched_terms) >= 1
    return {
        "id": "header_department",
        "label": "Header / department name",
        "category": "text",
        "status": "passed" if matched else "not_found",
        "matched": matched,
        "score": min(1.0, 0.5 + 0.2 * len(matched_terms)) if matched else 0.0,
        "explanation": (
            f"Found {len(matched_terms)} configured header keyword match(es) across page(s) "
            f"{', '.join(str(x) for x in matched_pages)}."
            if matched
            else "No configured government/department wording was detected in page headers."
        ),
        "match_count": len(matched_terms),
    }


def _check_document_id(pages: list[PageRecord], config: ScreeningConfig) -> dict[str, Any]:
    if not pages or not any(p.extracted_text.strip() for p in pages):
        return {
            "id": "document_id_pattern",
            "label": "Document / order / memo ID format",
            "category": "text",
            "status": "unavailable",
            "matched": False,
            "score": None,
            "explanation": "No selectable or OCR text is available to inspect reference ID patterns.",
        }

    matched_labels: list[str] = []
    matched_pages: set[int] = set()
    for p in pages:
        sample = p.extracted_text[:3500]
        if not sample:
            continue
        for item in config.id_patterns:
            try:
                if re.search(item["regex"], sample, flags=re.IGNORECASE):
                    if item["label"] not in matched_labels:
                        matched_labels.append(item["label"])
                    matched_pages.add(p.page_number)
            except re.error:
                continue

    matched = len(matched_labels) >= 1
    return {
        "id": "document_id_pattern",
        "label": "Document / order / memo ID format",
        "category": "text",
        "status": "passed" if matched else "not_found",
        "matched": matched,
        "score": 1.0 if matched else 0.0,
        "explanation": (
            f"Matched structural pattern(s): {', '.join(matched_labels)} "
            f"(page(s) {', '.join(str(x) for x in sorted(matched_pages))}). "
            "(Pattern format check only — not validated against any official registry.)"
            if matched
            else "No configured G.O., memo, letter, or notification ID pattern was detected."
        ),
    }


def _normalized_correlation(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        return 0.0
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
    den_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
    if den_a == 0.0 or den_b == 0.0:
        return 0.0
    return num / (den_a * den_b)


def _check_logo(
    pages: list[PageRecord], settings: Settings, config: ScreeningConfig
) -> dict[str, Any]:
    ref_paths = _list_logo_refs(settings, config)
    if not ref_paths:
        return {
            "id": "logo_match",
            "label": "Authorized department logo",
            "category": "visual",
            "status": "unavailable",
            "matched": False,
            "score": None,
            "explanation": (
                "No authorized logo reference images are configured "
                "(set CLEARDOC_LOGO_REF_DIR to enable template comparison)."
            ),
        }

    if not pages or not pages[0].image_path or not pages[0].image_path.is_file():
        return {
            "id": "logo_match",
            "label": "Authorized department logo",
            "category": "visual",
            "status": "unavailable",
            "matched": False,
            "score": None,
            "explanation": "Page 1 preview image is unavailable for visual logo comparison.",
        }

    best_score = 0.0
    best_ref = ""
    patch_size = 24
    try:
        with Image.open(pages[0].image_path) as page_img:
            gray = page_img.convert("L")
            w, h = gray.size
            header_crop = gray.crop((0, 0, w, max(1, int(h * 0.28))))
            hw, hh = header_crop.size
            # Sliding coarse grid over header band
            win = max(patch_size, min(hw, hh) // 2)
            step = max(12, win // 3)
            patches: list[list[float]] = []
            for y in range(0, max(1, hh - win + 1), step):
                for x in range(0, max(1, hw - win + 1), step):
                    p = header_crop.crop((x, y, x + win, y + win)).resize(
                        (patch_size, patch_size)
                    )
                    patches.append(list(p.get_flattened_data()))

            for ref_path in ref_paths:
                with Image.open(ref_path) as ref_img:
                    ref_vec = list(
                        ref_img.convert("L").resize((patch_size, patch_size)).get_flattened_data()
                    )
                for p_vec in patches:
                    corr = _normalized_correlation(p_vec, ref_vec)
                    if corr > best_score:
                        best_score = corr
                        best_ref = ref_path.name
    except OSError:
        return {
            "id": "logo_match",
            "label": "Authorized department logo",
            "category": "visual",
            "status": "unavailable",
            "matched": False,
            "score": None,
            "explanation": "Could not read logo reference image(s) for comparison.",
        }

    matched = best_score >= 0.72
    return {
        "id": "logo_match",
        "label": "Authorized department logo",
        "category": "visual",
        "status": "passed" if matched else "not_found",
        "matched": matched,
        "score": round(max(0.0, best_score), 3),
        "explanation": (
            f"Visual similarity to reference logo '{best_ref}' (score {best_score:.2f}). "
            "Not proof of authenticity."
            if matched
            else f"No configured reference logo exceeded the visual match threshold (best {best_score:.2f})."
        ),
    }


def _check_seal_or_stamp(pages: list[PageRecord]) -> dict[str, Any]:
    """Basic Pillow ink-color cluster heuristic in lower/margin regions.

    Only detects *appearance* of colored stamp ink; cannot verify official seals.
    """
    image_paths = [p.image_path for p in pages[:2] if p.image_path and p.image_path.is_file()]
    if not image_paths:
        return {
            "id": "seal_stamp",
            "label": "Seal / stamp appearance",
            "category": "visual",
            "status": "unavailable",
            "matched": False,
            "score": None,
            "explanation": "No rendered page images available for seal/stamp appearance check.",
        }

    best_ratio = 0.0
    for img_path in image_paths:
        try:
            with Image.open(img_path) as img:
                small = img.convert("HSV").resize((180, 240))
                w, h = small.size
                # Check lower 55% of page where official stamps typically appear
                crop = small.crop((0, int(h * 0.45), w, h))
                pixels = list(crop.get_flattened_data())
                total = len(pixels)
                if total == 0:
                    continue
                colored_ink = 0
                for hue, sat, val in pixels:
                    # Saturated non-white, non-black ink (blue/purple/red/green stamps)
                    if sat >= 75 and 35 <= val <= 235:
                        # Exclude bright pure yellow highlighters roughly
                        if not (30 <= hue <= 52 and sat < 140):
                            colored_ink += 1
                ratio = colored_ink / total
                if ratio > best_ratio:
                    best_ratio = ratio
        except OSError:
            continue

    # Typical rubber stamp covers roughly 0.4% to 12% of the lower half at thumbnail scale
    matched = 0.004 <= best_ratio <= 0.15
    score = round(min(1.0, best_ratio / 0.02), 3) if matched else 0.0
    return {
        "id": "seal_stamp",
        "label": "Seal / stamp appearance",
        "category": "visual",
        "status": "passed" if matched else "not_found",
        "matched": matched,
        "score": score,
        "explanation": (
            "Detected colored ink region consistent with a stamp or seal appearance "
            "(visual heuristic only — cannot prove a seal is genuine)."
            if matched
            else "No distinct colored stamp/seal ink region was detected on checked pages."
        ),
    }


def screen_document(
    pages: list[PageRecord], settings: Settings
) -> dict[str, Any]:
    config = load_screening_config(settings)
    has_readable_text = any(bool(p.extracted_text.strip()) for p in pages)

    header = _check_header_department(pages, config)
    doc_id = _check_document_id(pages, config)
    logo = _check_logo(pages, settings, config)
    seal = _check_seal_or_stamp(pages)
    checks = [header, doc_id, logo, seal]

    observed = [c for c in checks if c["status"] != "unavailable"]
    passed_ids = {c["id"] for c in checks if c["matched"]}
    passed_count = len(passed_ids)

    # Combined multi-evidence decision rule (never accept on a single feature alone!)
    if not has_readable_text:
        status = "uncertain"
        next_action = "retry_or_request_review"
        user_message = UNCERTAIN_MESSAGE
    elif "header_department" in passed_ids and (
        "document_id_pattern" in passed_ids
        or "logo_match" in passed_ids
        or "seal_stamp" in passed_ids
    ):
        status = "accepted"
        next_action = "proceed"
        user_message = ACCEPTED_ESTIMATE_MESSAGE
    elif passed_count >= 1:
        status = "uncertain"
        next_action = "retry_or_request_review"
        user_message = UNCERTAIN_MESSAGE
    else:
        status = "rejected"
        next_action = "stop"
        user_message = REJECTED_MESSAGE

    # Calculate confidence ONLY when enough checks actually executed
    confidence: float | None = None
    if len(observed) >= 2:
        weights = {
            "header_department": 0.35,
            "document_id_pattern": 0.30,
            "logo_match": 0.25,
            "seal_stamp": 0.10,
        }
        denom = sum(weights[c["id"]] for c in observed)
        numer = sum(weights[c["id"]] * float(c["score"] or 0.0) for c in observed)
        confidence = round(numer / denom, 3) if denom > 0 else None

    is_estimate = config.reference_mode != "department_configured" or logo["status"] == "unavailable"
    return {
        "status": status,
        "label": (
            "Format screening estimate"
            if is_estimate
            else "Department format screening"
        ),
        "reference_mode": config.reference_mode,
        "config_name": config.config_name,
        "authenticity_verified": False,
        "user_message": user_message,
        "next_action": next_action,
        "confidence": confidence,
        "disclaimer": (
            "Screening checks formatting signals only. It does NOT verify legal validity "
            "or official authenticity against any government registry."
        ),
        # Detailed checks are placed under diagnostics so the primary user banner does
        # not expose bypass hints while reviewers still have full transparency.
        "diagnostics": {
            "checks": checks,
            "observed_check_count": len(observed),
            "passed_check_count": passed_count,
            "has_readable_text": has_readable_text,
        },
    }
