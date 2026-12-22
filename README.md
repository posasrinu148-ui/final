# final
ClearDoc

ClearDoc is a web app for screening and proofreading Telugu government PDFs. It is designed to extract text from digital or scanned PDFs, flag possible Telugu and English spelling issues, and let a reviewer decide which suggestions to apply.

> **Status:** Project in development. OCR and government-document screening have been reported as working. Spell-check integration and the future grammar model still need implementation and evaluation.

## Current scope

- Telugu government documents only
- No login, authentication, user profiles, or persistent document history
- Temporary document processing for the current review session
- Government-document format screening before proofreading
- Scanned-PDF OCR and embedded-text extraction
- Telugu and English spelling checks
- Reviewer-controlled suggestions
- Future Telugu grammar and contextual correction model

Document screening is a format check based on visible evidence such as department header, logo, document number, and seal. It does **not** establish legal authenticity unless connected to an authoritative government registry.

## User flow

1. Open ClearDoc without signing in.
2. Upload a government PDF.
3. Screen the document for supported government-document indicators.
4. If screening is accepted, extract embedded text or run OCR for scanned pages.
5. Detect Telugu text and check Telugu and English spelling.
6. Review highlighted suggestions; accept, edit, or dismiss each one.
7. Optionally use read-aloud if a supported speech provider is configured.
8. Preview and export the reviewed document.
9. Remove temporary uploads and exports according to the session cleanup policy.

Rejected or uncertain screening results should stop or pause proofreading and explain the next step to the user.

## Architecture

The web application and ML work are kept separate until the ML model is trained and evaluated.

```text
cleardoc/
  references/       # Supplied design and database references
  web/              # Frontend, backend, database integration, OCR, spelling
  ml/               # Telugu data preparation, training, evaluation, model artifacts
```

The `web/` project must not import from `ml/`. Future integration should use a documented, versioned inference API or model package after evaluation is complete.

### Web components

- Frontend: follow the supplied design file and the framework already selected in the project
- Backend: Python with FastAPI
- PDF extraction: PyMuPDF for embedded text
- OCR: OCRmyPDF and Tesseract with Telugu language data (`tel`)
- Spelling: Hunspell with Telugu and English dictionaries, if compatible dictionary files are installed
- Storage: follow the supplied database design where compatible; keep uploaded files private and temporary

Exact providers, versions, configuration, and feature status must be recorded in `web/README.md` once verified in the implementation.

### ML plan

The planned grammar/context correction model is a sequence-to-sequence Transformer, for example mT5, fine-tuned on Telugu sentences paired with human-approved corrections. No custom model is considered trained until the team has suitable data, completes training, and evaluates it with Telugu reviewers.

Hunspell is a separate dictionary-based spelling checker, not the grammar model.

## Data and model resources

### Spell-check dictionaries

- Telugu Hunspell dictionary: `.dic` and `.aff` files from the Debian `hunspell-te` package. Check and preserve its license and notices before redistributing it.
- English Hunspell dictionary: select an English dictionary variant (for example US or GB) and preserve its attribution and license.
- Add a project allowlist for official department names, place names, abbreviations, and terminology. Keep it separate from the upstream dictionaries.

### Hugging Face data

- [Telugu pretraining text dataset](https://huggingface.co/datasets/harshasurampudi/telugu-tlm-pretrain): general Telugu text for language-model work; it is **not** a set of error/correction pairs.
- [Chitralekha Telugu OCR dataset](https://huggingface.co/datasets/gksriharsha/chitralekha): OCR image/text data, useful for OCR research, not grammar correction.

For supervised grammar correction, ClearDoc needs Telugu error-to-correction pairs reviewed by fluent speakers. Keep train, validation, and test splits separate, ideally by source document. Check all source licenses and privacy permissions before use.

## Correction behavior

- Preserve the original PDF and extracted source text.
- Present spelling and model output as suggestions only.
- Include page number and text offsets or bounding boxes when available.
- Do not silently apply changes.
- Do not treat low-confidence OCR as a confirmed spelling error.
- Keep grammar/context ML behind a separate provider interface until it is ready.

## Government document screening

Screening may inspect department/header text, logo references, document ID patterns, and seal/stamp appearance. Configure expected values only from approved, authoritative sources. Do not create fake department references or claim authenticity based only on visual indicators.

Suggested outcomes:

- `accepted`: enough indicators match the configured supported format
- `uncertain`: evidence is incomplete or OCR/visual checks are low confidence
- `rejected`: document does not match the supported formats

## Privacy

- Do not require user accounts.
- Do not keep document history or previous-upload lists.
- Keep PDFs private and temporary.
- Do not send documents to external providers unless explicitly configured and disclosed.
- Clean temporary files after the review session or export.
- Confirm department retention and privacy requirements before any production deployment.

## Development setup

Setup instructions depend on the actual project files and selected providers. Keep secrets in environment variables and provide an `.env.example` containing placeholder names only.

Typical development steps:

1. Install the frontend and backend dependencies listed in their respective folders.
2. Install Tesseract and the Telugu trained-data file; configure OCRmyPDF to use `tel`.
3. Configure the database according to the supplied database design, if persistent metadata is required.
4. Start the FastAPI backend and frontend using the commands documented in `web/README.md`.
5. Test with a selectable-text PDF and a scanned Telugu PDF.

Do not report a tool or language feature as working until it has been run against a representative sample.

## Milestones

1. Establish the project structure and preserve the supplied design/database references.
2. Implement the no-login web flow and temporary document handling.
3. Integrate government-document screening, PDF extraction, and Telugu OCR.
4. Integrate Telugu and English spell checking with reviewer actions.
5. Build and evaluate the Telugu grammar/context model separately, then integrate only after review.

## Limitations

- A logo, header, document number, or seal can be copied; screening is not proof of authenticity.
- OCR can misread Telugu characters; reviewers need to inspect uncertain regions.
- Spell-check dictionaries may flag valid names, variants, or official terms; maintain a reviewed allowlist.
- General Telugu text datasets do not automatically provide proofreading labels.
- Grammar and contextual corrections need human-reviewed Telugu evaluation before being used for official documents.
