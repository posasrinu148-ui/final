"""Tests for ClearDoc account-free screening, extraction, review, export, and cleanup."""

from __future__ import annotations

import uuid
from pathlib import Path

import pymupdf  # PyMuPDF
from fastapi.testclient import TestClient

from app.config import detect_telugu_font
from app.main import create_app
from app.screening import REJECTED_MESSAGE, UNCERTAIN_MESSAGE
from app.session_store import EphemeralSessionStore


def _make_pdf_bytes(text: str, use_telugu_font: bool = False) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    if use_telugu_font:
        font_path = detect_telugu_font("")
        if font_path is not None:
            page.insert_font(fontname="ClearDocTe", fontfile=str(font_path))
            page.insert_text((40, 72), text, fontname="ClearDocTe", fontsize=11.5)
            data = doc.tobytes()
            doc.close()
            return data
    page.insert_text((50, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _new_client(tmp_path: Path) -> tuple[TestClient, EphemeralSessionStore]:
    store = EphemeralSessionStore(tmp_path / "sessions")
    app = create_app(store=store)
    return TestClient(app), store


def test_health_and_no_auth_routes(tmp_path: Path) -> None:
    client, _store = _new_client(tmp_path)
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["language_scope"] == "te"
    assert data["auth_required"] is False
    assert data["storage_mode"] == "session_temp_only"
    assert data["database_required"] is False
    assert data["capabilities"]["ml_connected"] is False
    assert data["capabilities"]["screening"]["authenticity_verification"] is False
    assert data["capabilities"]["proofreading_engines"]["spelling"]["available"] is True
    assert data["capabilities"]["proofreading_engines"]["spelling"]["engine"] == "hunspell_te_dictionary"
    assert data["capabilities"]["proofreading_engines"]["grammar"]["available"] is False

    # Confirm obsolete auth endpoints are gone
    assert client.post("/api/auth/login", json={"email": "a@b.com", "password": "x"}).status_code == 404
    assert client.get("/api/auth/me").status_code == 404
    assert client.post("/api/auth/logout").status_code == 404


def test_rejects_non_pdf_upload(tmp_path: Path) -> None:
    client, _store = _new_client(tmp_path)
    res = client.post(
        "/api/documents",
        files={"file": ("notes.txt", b"hello plain text", "text/plain")},
    )
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "invalid_pdf"


def test_screening_rejects_non_government_pdf(tmp_path: Path) -> None:
    client, store = _new_client(tmp_path)
    pdf = _make_pdf_bytes(
        "My Weekend Grocery List\nApples, bananas, bread, coffee, and milk.\nTotal cost: 450."
    )
    res = client.post(
        "/api/documents",
        files={"file": ("grocery.pdf", pdf, "application/pdf")},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["processing_status"] == "screened_rejected"
    assert data["screening"]["status"] == "rejected"
    assert data["screening"]["user_message"] == REJECTED_MESSAGE
    assert data["screening"]["authenticity_verified"] is False
    assert data["screening"]["next_action"] == "stop"

    # Proofreading view must be blocked for rejected docs
    page_res = client.get(f"/api/documents/{data['id']}/pages/1")
    assert page_res.status_code == 409

    # Cleanup
    del_res = client.delete(f"/api/documents/{data['id']}")
    assert del_res.status_code == 200
    assert not any((tmp_path / "sessions").rglob("*.pdf"))
    store.wipe_all()


def test_screening_uncertain_on_single_signal_and_request_review(tmp_path: Path) -> None:
    client, store = _new_client(tmp_path)
    # Only header keyword, NO ID pattern, NO logo, NO stamp -> must be uncertain
    pdf = _make_pdf_bytes("Draft note mentioning a department meeting next Tuesday.")
    res = client.post(
        "/api/documents",
        files={"file": ("note.pdf", pdf, "application/pdf")},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["screening"]["status"] == "uncertain"
    assert data["screening"]["user_message"] == UNCERTAIN_MESSAGE
    assert data["screening"]["next_action"] == "retry_or_request_review"

    req_res = client.post(f"/api/documents/{data['id']}/request-review")
    assert req_res.status_code == 200
    assert req_res.json()["human_review_requested"] is True

    store.wipe_all()


def test_accepted_telugu_document_review_export_and_cleanup(tmp_path: Path) -> None:
    client, store = _new_client(tmp_path)
    sample_text = (
        "Government of Andhra Pradesh - Education Department\n"
        "G.O. Ms. No. 42\n"
        "ఆంధ్రప్రదేశ్  ప్రభుత్వం అధికారిక ప్రకటన , విడుదల చేయబడింది."
    )
    pdf = _make_pdf_bytes(sample_text, use_telugu_font=True)
    res = client.post(
        "/api/documents",
        files={"file": ("go_telugu.pdf", pdf, "application/pdf")},
    )
    assert res.status_code == 201
    doc = res.json()
    assert doc["screening"]["status"] == "accepted"
    assert doc["screening"]["label"] == "Format screening estimate"
    assert doc["screening"]["authenticity_verified"] is False
    assert doc["language"]["language_code"] == "te"
    assert doc["language"]["supported"] is True

    doc_id = doc["id"]
    page_res = client.get(f"/api/documents/{doc_id}/pages/1")
    assert page_res.status_code == 200
    page = page_res.json()
    suggestions = page["suggestions"]
    assert len(suggestions) >= 1

    # Verify Unicode code-point offset integrity
    extracted = page["extracted_text"]
    for s in suggestions:
        assert extracted[s["start_offset"] : s["end_offset"]] == s["original_text"]

    # Accept first suggestion and verify idempotency
    first = suggestions[0]
    req_id = str(uuid.uuid4())
    dec1 = client.patch(
        f"/api/documents/{doc_id}/suggestions/{first['id']}",
        json={"action": "accept", "request_id": req_id},
    )
    assert dec1.status_code == 200
    assert dec1.json()["suggestion"]["decision"] == "accepted"

    replay = client.patch(
        f"/api/documents/{doc_id}/suggestions/{first['id']}",
        json={"action": "accept", "request_id": req_id},
    )
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True

    # Edit second suggestion if present
    if len(suggestions) > 1:
        second = suggestions[1]
        dec2 = client.patch(
            f"/api/documents/{doc_id}/suggestions/{second['id']}",
            json={"action": "edit", "new_text": second["proposed_correction"], "request_id": str(uuid.uuid4())},
        )
        assert dec2.status_code == 200
        assert dec2.json()["suggestion"]["decision"] == "edited"

    # Cross-session isolation: another browser session cannot access this temp doc
    other_client = TestClient(create_app(store=store))
    assert other_client.get(f"/api/documents/{doc_id}").status_code == 404
    assert other_client.delete(f"/api/documents/{doc_id}").status_code == 404

    # Export PDF (if local Telugu font is available) and verify Telugu text round-trips
    if detect_telugu_font("") is not None:
        pdf_exp = client.post(f"/api/documents/{doc_id}/exports", json={"format": "pdf"})
        assert pdf_exp.status_code == 201
        pdf_dl = client.get(pdf_exp.json()["download_url"])
        assert pdf_dl.status_code == 200
        assert pdf_dl.headers["content-type"] == "application/pdf"
        with pymupdf.open(stream=pdf_dl.content, filetype="pdf") as out_pdf:
            extracted_back = out_pdf[0].get_text("text")
            assert "ఆంధ్రప్రదేశ్" in extracted_back

    # Export TXT and delete temporary files on download
    exp_res = client.post(f"/api/documents/{doc_id}/exports", json={"format": "txt"})
    assert exp_res.status_code == 201
    dl_url = exp_res.json()["download_url"]
    dl_res = client.get(f"{dl_url}?delete_after=true")
    assert dl_res.status_code == 200
    assert "text/plain" in dl_res.headers["content-type"]

    # After delete_after=true, document and temp PDF must be gone
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert not any((tmp_path / "sessions").rglob("*.pdf"))
    store.wipe_all()


def test_clear_session_removes_all_temp_files(tmp_path: Path) -> None:
    client, store = _new_client(tmp_path)
    pdf = _make_pdf_bytes("Grocery receipt\nMilk 60\nEggs 90")
    res = client.post("/api/documents", files={"file": ("a.pdf", pdf, "application/pdf")})
    assert res.status_code == 201
    assert any((tmp_path / "sessions").rglob("*.pdf"))

    clear_res = client.delete("/api/session")
    assert clear_res.status_code == 200
    assert clear_res.json()["deleted_documents"] == 1
    assert not any((tmp_path / "sessions").rglob("*.pdf"))
    store.wipe_all()


def test_scanned_pdf_ocr_behavior_and_honest_capability(tmp_path: Path) -> None:
    """Create a pure image-only (scanned) Telugu PDF and test OCRmyPDF + Tesseract behavior."""
    # Render a Telugu text page to an image, then wrap ONLY the image into a PDF (no text layer!)
    src_pdf = _make_pdf_bytes(
        "Government of Andhra Pradesh - Department of Education\n"
        "G.O. Ms. No. 77\n"
        "ఆంధ్రప్రదేశ్ ప్రభుత్వ అధికారిక ప్రకటన.",
        use_telugu_font=True,
    )
    with pymupdf.open(stream=src_pdf, filetype="pdf") as d:
        pix = d[0].get_pixmap(dpi=200, alpha=False)
        img_bytes = pix.tobytes("png")
    img_pdf = pymupdf.open()
    pg = img_pdf.new_page(width=595.28, height=841.89)
    pg.insert_image(pg.rect, stream=img_bytes)
    scanned_bytes = img_pdf.tobytes()
    img_pdf.close()

    client, store = _new_client(tmp_path)
    health = client.get("/api/health").json()
    ocr_cap = health["capabilities"]["ocr"]
    assert ocr_cap["ocrmypdf_available"] is True
    assert ocr_cap["tessdata_dir_ready"] is True

    res = client.post(
        "/api/documents",
        files={"file": ("scanned_go.pdf", scanned_bytes, "application/pdf")},
    )
    assert res.status_code == 201
    doc = res.json()

    if ocr_cap["available"]:
        # When Tesseract is installed with tel.traineddata, real OCR runs!
        assert doc["pages"][0]["extraction_method"] == "ocr"
        assert doc["ocr_pdf_available"] is True
        ocr_dl = client.get(doc["ocr_pdf_url"])
        assert ocr_dl.status_code == 200
        assert ocr_dl.headers["content-type"] == "application/pdf"
        if doc["screening"]["status"] == "accepted":
            assert doc["ocr_review_required"] is True
            assert doc["processing_status"] == "ocr_review_pending"
            conf_res = client.post(f"/api/documents/{doc['id']}/confirm-ocr")
            assert conf_res.status_code == 200
            assert conf_res.json()["ocr_confirmed"] is True
    else:
        # When Tesseract binary is missing, never fabricate OCR text!
        assert doc["pages"][0]["extraction_method"] == "unavailable"
        assert doc["screening"]["status"] == "uncertain"

    store.wipe_all()
