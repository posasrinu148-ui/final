"""Standalone, decoupled Telugu RAG + ML grammatical-error detection inference API.

This module is NOT imported by `web/`. It exposes a stable, versioned contract
(`telugu_ged_rag_v1`) for future HTTP API or package integration.

CLI usage:
    python ml/inference.py "ఈయన స్వంబు మనువు యోక్క కొడుకు."
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

ML_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ML_ROOT))

from training.features import TELUGU_WORD_RE, extract_orthographic_features  # noqa: E402

MODEL_DIR = ML_ROOT / "models" / "telugu_ged_v1"
SENTENCE_SPLIT_RE = re.compile(r"[^.!?\n]+[.!?]?")

_CACHE: dict[str, Any] = {}


def _load_artifacts(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    key = str(model_dir.resolve())
    if key in _CACHE:
        return _CACHE[key]
    rag = joblib.load(model_dir / "rag_index.joblib")
    bundle = joblib.load(model_dir / "sentence_models.joblib")
    token_clf = joblib.load(model_dir / "token_detector.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    loaded = {"rag": rag, "bundle": bundle, "token_clf": token_clf, "metadata": metadata}
    _CACHE[key] = loaded
    return loaded


def _score_sentence(text: str, rag, bundle: dict[str, Any]) -> float:
    rag_f = rag.extract_rag_features([text], exclude_exact_pair_texts=False)
    ortho_f = extract_orthographic_features([text])
    dense_raw = np.hstack([rag_f, ortho_f])
    dense = bundle["scaler"].transform(dense_raw)
    X_tfidf = hstack(
        [bundle["char_vec"].transform([text]), bundle["word_vec"].transform([text])]
    )
    X_all = hstack([X_tfidf, csr_matrix(dense)])
    w = bundle["weights"]
    p_lr = float(bundle["rag_lr"].predict_proba(X_all)[0, 1])
    p_svc = float(bundle["rag_svc"].predict_proba(X_all)[0, 1])
    p_rf = float(bundle["rag_rf"].predict_proba(dense_raw)[0, 1])
    return w["rag_lr"] * p_lr + w["rag_svc"] * p_svc + w["rag_rf"] * p_rf


def _score_words(text: str, rag, token_clf) -> list[dict[str, Any]]:
    matches = list(TELUGU_WORD_RE.finditer(text))
    if not matches:
        return []
    n_toks = max(1, len(matches))
    feats = []
    for idx, m in enumerate(matches):
        w = m.group(0)
        clean_freq = rag.clean_vocab.get(w, 0)
        err_freq = rag.error_src_vocab.get(w, 0)
        in_typo_map = 1.0 if w in rag.err_token_map else 0.0
        nll = rag.char_lm.word_anomaly_score(w)
        n_halant = w.count("\u0C4D")
        n_matra = sum(1 for ch in w if 0x0C3E <= ord(ch) <= 0x0C4C)
        feats.append(
            [
                len(w) / 10.0,
                float(idx) / n_toks,
                float(clean_freq == 0),
                min(5.0, float(clean_freq)) / 5.0,
                min(5.0, float(err_freq)) / 5.0,
                in_typo_map,
                nll,
                n_halant / max(1, len(w)),
                n_matra / max(1, len(w)),
            ]
        )
    probs = token_clf.predict_proba(np.asarray(feats, dtype=np.float32))[:, 1]
    flagged: list[dict[str, Any]] = []
    for m, prob in zip(matches, probs):
        w = m.group(0)
        if float(prob) >= 0.65 or w in rag.err_token_map:
            flagged.append(
                {
                    "word": w,
                    "start_offset": m.start(),
                    "end_offset": m.end(),
                    "error_score": round(float(prob), 4),
                    "rag_known_fix": rag.err_token_map.get(w),
                }
            )
    return flagged


def predict_page(
    extracted_text: str,
    page_number: int = 1,
    language_code: str = "te",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run decoupled Telugu RAG + ML grammatical-error detection on untouched text."""
    if language_code != "te":
        raise ValueError(f"Unsupported language_code '{language_code}'. Only 'te' is trained.")

    artifacts = _load_artifacts()
    rag = artifacts["rag"]
    bundle = artifacts["bundle"]
    token_clf = artifacts["token_clf"]
    meta = artifacts["metadata"]
    th = float(threshold if threshold is not None else bundle["default_threshold"])

    suggestions: list[dict[str, Any]] = []
    sentence_results: list[dict[str, Any]] = []

    for m in SENTENCE_SPLIT_RE.finditer(extracted_text):
        seg = m.group(0)
        stripped = seg.strip()
        if not stripped or not TELUGU_WORD_RE.search(stripped):
            continue
        lead_ws = len(seg) - len(seg.lstrip())
        abs_start = m.start() + lead_ws
        abs_end = abs_start + len(stripped)

        prob = _score_sentence(stripped, rag, bundle)
        has_error = prob >= th
        evidence = rag.retrieve_evidence(stripped, top_k=3) if has_error else []
        flagged_words = _score_words(stripped, rag, token_clf) if has_error else []

        sentence_results.append(
            {
                "start_offset": abs_start,
                "end_offset": abs_end,
                "text": stripped,
                "has_error": has_error,
                "confidence": round(prob, 4),
                "flagged_words": flagged_words,
                "rag_evidence": evidence,
            }
        )

        if has_error:
            # Emit exact grounded RAG word fixes when known; otherwise emit sentence review flag
            known_fixes = [fw for fw in flagged_words if fw["rag_known_fix"]]
            if known_fixes:
                for fw in known_fixes:
                    s_off = abs_start + fw["start_offset"]
                    e_off = abs_start + fw["end_offset"]
                    suggestions.append(
                        {
                            "issue_type": "grammar",
                            "original_text": extracted_text[s_off:e_off],
                            "proposed_correction": fw["rag_known_fix"],
                            "explanation": (
                                f"Flagged by Telugu RAG+ML error detector (sentence p={prob:.2f}) "
                                "and matched a known correction pattern in training memory."
                            ),
                            "confidence": round(max(prob, fw["error_score"]), 4),
                            "start_offset": s_off,
                            "end_offset": e_off,
                            "model_version": meta["model_version"],
                            "rag_evidence_count": len(evidence),
                        }
                    )
            else:
                suggestions.append(
                    {
                        "issue_type": "grammar",
                        "original_text": extracted_text[abs_start:abs_end],
                        "proposed_correction": extracted_text[abs_start:abs_end],
                        "explanation": (
                            f"Potential Telugu grammatical/orthographic issue detected by RAG+ML "
                            f"(score {prob:.2f}). Human review required (no auto-rewrite)."
                        ),
                        "confidence": round(prob, 4),
                        "start_offset": abs_start,
                        "end_offset": abs_end,
                        "model_version": meta["model_version"],
                        "rag_evidence_count": len(evidence),
                    }
                )

    return {
        "language_code": "te",
        "page_number": page_number,
        "model_version": meta["model_version"],
        "threshold": th,
        "sentences": sentence_results,
        "suggestions": suggestions,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python ml/inference.py \"<telugu text>\"", file=sys.stderr)
        raise SystemExit(1)
    result = predict_page(sys.argv[1], page_number=1, language_code="te")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
