# ClearDoc — `web/`

Account-free, **session-only Telugu (`te`) government PDF proofreading** web application.

## Independence Guarantee

- `web/` **does not** import code, read datasets, or load model files from `../ml/`.
- Future Telugu ML spelling/grammar integration will use a documented versioned boundary (`CLEARDOC_ML_INFERENCE_URL` or versioned package) only after `ml/` completes evaluation.
- No secrets or credentials are committed. All configuration uses environment variables (`web/backend/.env`, gitignored).

## Key Product Changes (No Accounts · Screening First · Temporary Sessions)

- **Removed completely:** Login, sign-out, auth routes (`/api/auth/*`), auth guards (`ProtectedRoute`), `AuthContext`, `LoginPage`, `DashboardPage`, `auth.py`, `hash_password.py`, `db.py`, user profiles, account menus, recent work, document history, and previous uploads.
- **Preserved:** Stitch green light/dark design tokens, `Red Hat Display`, `Commissioner`, `Spline Sans Mono`, `Material Symbols Outlined`, `Noto Sans Telugu`, Telugu-only (`te`) scope, human-controlled `accept` / `edit` / `dismiss` suggestion review, normalized bounding boxes, Unicode code-point offsets (`Array.from(text).slice(start, end)`), and end-to-start `reviewed_text` reconstruction.
- **Added:**
  1. Direct government PDF upload (no account).
  2. **Government-document screening** before language detection and proofreading.
  3. Selectable text extraction + page PNG preview via PyMuPDF (and optional local Tesseract `tel` OCR).
  4. Telugu-only script detection (`\u0C00`–`\u0C7F`).
  5. Honest deterministic formatting/punctuation checks while clearly showing spelling/grammar ML as unavailable.
  6. Side-by-side preview, `Accept` / `Edit` / `Dismiss` review, optional browser Telugu TTS check, and temporary `.txt` / `.pdf` export.
  7. Ephemeral per-session private file storage with safe deletion and TTL cleanup.

## Government-Document Screening (Format Screening Estimate)

> **Important:** Checking a header, ID pattern, logo similarity, or seal appearance **does NOT prove a document is legally valid or authentic**. Only a connection to an authoritative government registry can verify authenticity.

Before language detection or proofreading runs, `app/screening.py` evaluates:

1. **Header / department name (text):** Configured department keywords on page 1 (or generic unverified Telugu/English estimate terms if no department config is set).
2. **Document / order / memo ID pattern (text):** Configured regex patterns (or generic structural formats like `G.O. Ms. No.`, `Memo No.`, `ఉత్తర్వు సంఖ్య`). Format only — never validated against a registry.
3. **Authorized logo (visual):** Optional normalized grayscale patch correlation against images in `CLEARDOC_LOGO_REF_DIR`. Reports `unavailable` if no authorized reference images are configured.
4. **Seal / stamp appearance (visual):** Basic Pillow HSV colored-ink heuristic in lower page regions. Appearance only — cannot verify a genuine seal.

Decision rules combine evidence (never accepting on a single feature alone):
- **`accepted`** — Requires header/department match **plus** at least one corroborating signal (`document_id_pattern`, `logo_match`, or `seal_stamp`). Always labeled **Format screening estimate** when no authoritative department config / logo refs are loaded.
- **`uncertain`** — Single signal only, or scanned pages with OCR unavailable. Pauses proofreading and shows the uncertain message with **Try another PDF** and **Request human review**.
- **`rejected`** — Zero signals on readable text pages. Stops proofreading and blocks page/export routes (`HTTP 409`).

Internal check details are placed under `diagnostics` (inside a collapsed **Reviewer diagnostics** `<details>` panel) rather than exposed in the primary user banner.

## Privacy, Storage & What Gets Deleted

- **Temporary only:** Uploaded PDFs, rendered page PNGs, and generated exports live in a private OS temp folder (`CLEARDOC_TEMP_DIR` or `<system-temp>/cleardoc_sessions/<session_id>/<doc_id>/`) isolated by a random opaque `HttpOnly` browser-session cookie (`cleardoc_session_id` — **not** a user account or login).
- **What gets deleted and when:**
  - **Immediate delete:** Clicking **Clear session** (`DELETE /api/session`), **Try another PDF / Upload eligible PDF** (`DELETE /api/documents/{id}`), or exporting with **Delete after download** checked (`?delete_after=true`).
  - **Automatic expiry:** Background sweep removes expired documents after `CLEARDOC_TEMP_TTL_MINUTES` (default `30` minutes) and removes temp directories on backend shutdown.
  - **Safe order:** Files on disk are removed first, then empty directories, then in-memory metadata. Document text is never logged.
- **No external document transmission:** Everything runs locally unless an operator explicitly configures an external provider in the future.

## Database Design Compatibility Note

The preserved reference PDF (`references/database-design/cleardoc_database_design_postgresql_mvp.pdf`) assumes persistent PostgreSQL storage (`documents`, `document_pages`, `proofreading_suggestions`, `review_events`, `exports`).

To satisfy the **session-only, no-history, no-accounts** requirement without losing schema compatibility:
- Active runtime uses private temporary files + in-memory metadata (`storage_mode: "session_temp_only"`, `database_required: false`). Full document text is **not** stored in PostgreSQL.
- `web/backend/migrations/001_initial_schema.sql` is preserved as an **optional future schema** with the smallest compatible changes: Telugu-only seed (`'te'`), anonymous ephemeral `owner_ref` comment, and `delete_after` reduced from `7 days` to `30 minutes`.
- `psycopg[binary]` is commented out in `requirements.txt` because no DB connection is needed in session-only mode.

## Features Requiring Configuration or Authoritative Data

| Feature | Current local state | What is needed to enable / upgrade |
| --- | --- | --- |
| Department screening rules | Generic unverified estimate terms | Point `CLEARDOC_SCREENING_CONFIG_PATH` to a department-approved JSON (template: `web/backend/config/screening_profiles.example.json`) |
| Authorized logo matching | `unavailable` | Add approved logo PNG/JPG files and set `CLEARDOC_LOGO_REF_DIR` |
| Scanned Telugu OCR | OCRmyPDF `17.15.1` installed from attached zip + `tel.traineddata` copied to `web/backend/tessdata/`; Tesseract binary required | Install Tesseract 64-bit (`winget install -e --id tesseract-ocr.tesseract`) or set `CLEARDOC_TESSERACT_CMD`. Ghostscript 64-bit is optional (needed only for PDF/A conversions; ClearDoc uses `--output-type pdf`). |
| Telugu spelling / grammar / terminology | `unavailable` | Evaluate and expose `ml/` behind a versioned inference interface (not connected yet) |
| Telugu PDF export | Auto-checks system font (`Nirmala.ttc` on Windows) | Set `CLEARDOC_TELUGU_FONT_PATH` (e.g., `NotoSansTelugu-Regular.ttf`) on Linux/servers without Telugu fonts |
| Read-aloud Telugu TTS | Checks browser `speechSynthesis` for a `te*` voice | Requires a Telugu voice installed in the user's browser/OS |
| Official authenticity validation | Not implemented | Requires integration with an authoritative government registry |

## Environment Variables (`web/backend/.env.example`)

All optional — defaults work locally with zero secrets:
- `CLEARDOC_ENV`, `CLEARDOC_FRONTEND_ORIGIN`
- `CLEARDOC_TEMP_DIR`, `CLEARDOC_TEMP_TTL_MINUTES` (default `30`)
- `CLEARDOC_MAX_UPLOAD_MB` (default `20`), `CLEARDOC_MAX_PAGES` (default `50`)
- `CLEARDOC_COOKIE_SECURE` (`false` in local HTTP dev, `true` in HTTPS production)
- `CLEARDOC_SCREENING_CONFIG_PATH`, `CLEARDOC_LOGO_REF_DIR`
- `CLEARDOC_TESSERACT_CMD`, `CLEARDOC_TESSDATA_DIR`, `CLEARDOC_OCR_MIN_CHARS` (default `25`)
- `CLEARDOC_TELUGU_FONT_PATH`

## OCR Support (OCRmyPDF + Tesseract `tel`)

- **Attached sources inspected:**
  - `OCRmyPDF-main.zip` (`ocrmypdf` **17.15.1**, `requires-python >= 3.11`, installed directly into `web/backend/.venv` with `uharfbuzz`, `pikepdf[pdfa]`, `pypdfium2`, `pdfminer.six`, `fpdf2`, `img2pdf`).
  - `tel.traineddata` (**54,446,537 bytes**, `51.92 MB`, SHA-256 `9DB74228A36FCDBCDE54E6E6118C0998B2FB73ED84C9E42B52062009C5BECD66`), copied unchanged to `web/backend/tessdata/tel.traineddata` (gitignored).
- **Flow (`app/ocr_service.py` + `app/pdf_processor.py`):**
  1. Attempts embedded selectable text extraction first via PyMuPDF.
  2. Pages with fewer than `CLEARDOC_OCR_MIN_CHARS` (default `25`) non-whitespace characters are treated as scanned.
  3. Runs **OCRmyPDF** (`language=["tel"]`, `skip_text=True`, `output_type="pdf"`, `tesseract_oem=1`) to produce a temporary searchable PDF (`ocr_searchable.pdf`) while leaving `source.pdf` unchanged.
  4. Runs Tesseract TSV (`-l tel --oem 1 tsv`) to collect normalized `(0–1)` top-left word bounding boxes and OCR confidence (`0–1`, low-confidence threshold `0.70`).
  5. Holds proofreading at `ocr_review_pending` until the reviewer inspects the OCR result and clicks **Confirm OCR text & continue** (`POST /api/documents/{id}/confirm-ocr`).
  6. Serves the temporary searchable OCR PDF via `GET /api/documents/{id}/ocr-pdf` (`Cache-Control: no-store`).
- **Windows prerequisite:** Tesseract 64-bit must be installed (Administrator prompt usually required): `winget install -e --id tesseract-ocr.tesseract`. Ghostscript is only needed for PDF/A conversion (`--output-type pdfa`).

## Local Setup

### Backend (`web/backend/`)

```powershell
cd web\backend
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app.main:app --reload --host 127.0.0.1 --port 8000
```

Run tests:

```powershell
.\.venv\Scripts\pytest.exe -v
```

### Frontend (`web/frontend/`)

```powershell
cd web\frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` to `http://127.0.0.1:8000`.
