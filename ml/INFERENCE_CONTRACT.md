# ClearDoc `ml/` Inference Interface Contract (`telugu_ged_rag_v1`)

> **Status:** Standalone only. **Not connected to `web/` yet.**
> Connect only after reviewing `ml/evaluation/EVALUATION_REPORT.md` and validating on a held-out government Telugu test set.

## Planned Boundary

- **Recommended integration:** Wrap `ml/inference.py::predict_page(...)` in a dedicated, versioned HTTP microservice (e.g., `POST /v1/proofread/detect`), configured via `CLEARDOC_ML_INFERENCE_URL` in `web/backend/.env`.
- `web/` must **never** import `ml/` Python modules or load `.joblib` artifacts directly.

## Request Schema

```json
{
  "language_code": "te",
  "page_number": 1,
  "extracted_text": "untouched Unicode Telugu page text",
  "threshold": 0.50
}
```

## Response Schema

```json
{
  "language_code": "te",
  "page_number": 1,
  "model_version": "telugu_ged_rag_v1",
  "threshold": 0.5,
  "sentences": [
    {
      "start_offset": 0,
      "end_offset": 31,
      "text": "...",
      "has_error": true,
      "confidence": 0.78,
      "flagged_words": [
        {
          "word": "యోక్క",
          "start_offset": 17,
          "end_offset": 22,
          "error_score": 0.81,
          "rag_known_fix": "యొక్క"
        }
      ],
      "rag_evidence": [
        {
          "similarity": 0.42,
          "erroneous_example": "...",
          "corrected_example": "...",
          "edits": []
        }
      ]
    }
  ],
  "suggestions": [
    {
      "issue_type": "grammar",
      "original_text": "యోక్క",
      "proposed_correction": "యొక్క",
      "explanation": "...",
      "confidence": 0.81,
      "start_offset": 17,
      "end_offset": 22,
      "model_version": "telugu_ged_rag_v1",
      "rag_evidence_count": 3
    }
  ]
}
```

## Offset Invariant

All `start_offset` / `end_offset` values are **0-based Unicode code point indices** into the exact `extracted_text` string received (`extracted_text[start_offset:end_offset] == original_text`).
