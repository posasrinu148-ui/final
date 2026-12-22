
# ClearDoc (Telugu-Only Restart)

ClearDoc is a human-in-the-loop proofreading system for official **Telugu (`te`)** government PDFs.
live link: ``https://final-production-91a8a90f.up.railway.app``

Workflow goal:
1. Accept PDF uploads (stored privately outside the database).
2. Extract embedded Unicode text or run OCR on scanned pages.
3. Check Telugu spelling, grammar, punctuation, terminology, and formatting.
4. Present proposed corrections alongside the original page for human review (`accept`, `edit`, or `dismiss` — no correction is applied without a human decision).
5. Optionally read reviewed Telugu text aloud (on-demand text-to-speech; audio files are not stored).
6. Export the reviewer-approved document (`pdf` or `txt`).

> **Scope rule:** Only **Telugu (`te`)** is in scope for this restart. Do not add Bengali, Hindi, Assamese, or other languages.

## Repository Structure

This workspace root serves as the `cleardoc/` project root:

```text
.
├── .gitignore
├── README.md
├── references/
│   ├── frontend-design/
│   │   ├── stitch_cleardoc_proofreading_app.zip
│   │   └── stitch_cleardoc_proofreading_app/   # 7 static HTML + Tailwind prototypes
│   └── database-design/
│       └── cleardoc_database_design_postgresql_mvp.pdf
├── web/                    # Independent web frontend + FastAPI/PostgreSQL backend
│   ├── README.md
│   ├── frontend/
│   └── backend/
│       └── migrations/
└── ml/                     # Independent Telugu data, training, evaluation, and models
    ├── README.md
    ├── data/
    │   ├── raw/
    │   ├── processed/
    │   └── reviewed/
    ├── training/
    ├── evaluation/
    └── models/
```

Empty folders contain 0-byte `.gitkeep` markers only — no datasets, model weights, or application code exist yet.

## Strict Separation: `web/` vs `ml/`

- `web/` and `ml/` are **independent projects**.
- `web/` **must not** import modules or read training artifacts directly from `ml/`.
- `ml/` **must not** depend on the running `web/` server or PostgreSQL database.
- Do **not** integrate the trained Telugu model into `web/` until `ml/` has:
  1. a completed, documented evaluation in `ml/evaluation/`, and
  2. a stable, versioned inference interface.

### Planned Future Interface Boundary (Documented Only — Not Connected)

When integration is approved, `web/backend/` will call the Telugu proofreading engine across a clean, replaceable boundary:

- **Primary option:** Versioned local/internal HTTP inference API (configured via environment variable in `web/backend/`, never hardcoded credentials).
- **Alternative option:** Versioned model package installed independently with a documented input/output contract.

Conceptual contract (to be finalized after `ml/` evaluation):
- **Input:** `language_code: "te"`, `page_number`, and untouched `extracted_text` (Unicode string).
- **Output:** list of suggestions matching the database fields — `issue_type` (`spelling` | `grammar` | `punctuation` | `terminology` | `formatting`), `original_text`, `proposed_correction`, `explanation`, `confidence` (`0–1`), `start_offset` / `end_offset` (0-based Unicode code points, `[start, end)`), and `model_version`.

The backend remains responsible for computing/normalizing `bounding_boxes`, generating `dedupe_key`, storing suggestions in PostgreSQL, and enforcing human review.

## Reference Findings & Open Questions

The preserved files in `references/` contain important baseline designs plus several **scope gaps and uncertainties** to resolve before implementation:

1. **Frontend design (`references/frontend-design/`):**
   - Static HTML5 prototypes exported from **Google Stitch**, styled with **Tailwind CSS CDN** and an inline `tailwind.config` design-token script (`darkMode: 'class'`).
   - **No JS frontend framework** (e.g., React, Next.js, Vue) is specified in the zip.
   - Contains 7 screens: `landing_page`, `home_page`, `loading_screen`, `editing_page`, `log_in_page`, `sign_in_page` (actually account creation), and `login_pop_up`.
   - Fonts (`Red Hat Display`, `Commissioner`, `Spline Sans Mono`, `Material Symbols Outlined`) do **not** yet include a Telugu font.
   - Mockups show English text, `.docx`/`.txt` uploads, Google Drive import, and user account screens — none of which align cleanly with the Telugu-only PDF MVP database design.
   - Missing UI elements needed for the product scope: PDF page viewer with bounding-box overlays, suggestion **Edit** action, **Read-Aloud (TTS)** control, **OCR low-confidence / language review** warnings, export format/status UI, issue explanations/types, and document delete control.
   - Mockup HTML contains hardcoded personal/placeholder contact info and user profile text that must be removed before production.
2. **Database design (`references/database-design/cleardoc_database_design_postgresql_mvp.pdf`):**
   - Targets **PostgreSQL 13+**, **FastAPI**, **PyMuPDF**, **Tesseract**, **IndicLID**, and private file/object storage (`owner_ref` opaque session/user ID, no user accounts/passwords in MVP).
   - Written for an earlier 4-language hackathon draft (`te`, `bn`, `hi`, `as`). For this restart, seed and permit **Telugu (`te`) only**.
   - **Uncertainties to decide before coding:**
     - Frontend framework choice (`web/frontend/`).
     - Whether to use IndicLID strictly as a Telugu verification check or a simpler script-detection check.
     - Private storage backend (local filesystem vs. object storage) and legal government retention period (the PDF's 7-day `delete_after` is a demo placeholder).
     - Authentication/session model (`owner_ref` vs. the login/signup screens in the Stitch mockups).
     - Telugu TTS provider/API and Telugu-capable PDF export shaping/font engine.
     - Exact inference hosting boundary (`HTTP API` vs. versioned package) once `ml/` is evaluated.

## Next Implementation Stages

1. **Stage 1 — Lock architecture decisions:** Confirm frontend framework, auth/session model, storage backend, Telugu font, retention policy, and PDF export engine.
2. **Stage 2 — `web/backend/` foundation:** Configure PostgreSQL 13+, create Telugu-only migration `001` (adapted from `references/database-design/`), `.env` config, and core FastAPI endpoints + tests.
3. **Stage 3 — `web/backend/` document pipeline:** Add upload, atomic processing claim, PyMuPDF/Tesseract Telugu extraction, offset/bounding-box calculation, soft-delete cleanup, and export builder.
4. **Stage 4 — `web/frontend/` UI:** Rebuild the Stitch design tokens with a Telugu font, PDF.js viewer + bbox overlays, `accept`/`edit`/`dismiss` review workflow, OCR warnings, export UI, and on-demand Telugu TTS control.
5. **Stage 5 — `ml/` independently:** Curate licensed Telugu proofreading data under `ml/data/`, build training and evaluation pipelines, benchmark against baselines, and publish an evaluation report + stable inference contract.
6. **Stage 6 — Controlled integration:** Connect `web/backend/` to the versioned `ml/` inference interface only after Stage 5 passes acceptance criteria.

## Current Status

- [x] Project structure scaffolded and reference attachments preserved.
- [x] `web/` updated to **no-account, session-only** Telugu government PDF proofreading: login/auth/profiles/history removed, government-document format screening added before language detection/proofreading, PyMuPDF extraction & page previews, Telugu script detection, honest unavailable states (OCR, ML spelling/grammar, logo refs, TTS), interactive `accept`/`edit`/`dismiss` review, `.txt`/`.pdf` export, and safe temporary-file cleanup (see [web/README.md](web/README.md)).
- [ ] Optional department screening config, authorized logo reference images, and local Tesseract `tel` OCR traineddata.
- [ ] `ml/` Telugu proofreading dataset, training, and evaluation (still intentionally separate and unconnected).
