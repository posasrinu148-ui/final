"""Evaluate trained Telugu RAG + ML models on the untouched IndicGEC 2025 dev split.

Reports TWO honest views:
1. Balanced paired dev set (84 erroneous inputs + 100 clean human references = 184 sentences)
   — measures real discriminative power without class-imbalance inflation.
2. Original raw dev split (100 inputs: 84 error, 16 clean)
   — matches the exact IndicGEC 2025 dev distribution.

Writes `ml/evaluation/metrics.json` and `ml/evaluation/EVALUATION_REPORT.md`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ML_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_ROOT))

from training.features import extract_orthographic_features  # noqa: E402

PROC_DIR = ML_ROOT / "data" / "processed"
MODEL_DIR = ML_ROOT / "models" / "telugu_ged_v1"
EVAL_DIR = ML_ROOT / "evaluation"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_models(
    texts: list[str],
    rag,
    bundle: dict[str, Any],
) -> dict[str, np.ndarray]:
    rag_f = rag.extract_rag_features(texts, exclude_exact_pair_texts=False)
    ortho_f = extract_orthographic_features(texts)
    dense_raw = np.hstack([rag_f, ortho_f])
    dense = bundle["scaler"].transform(dense_raw)

    X_tfidf = hstack(
        [bundle["char_vec"].transform(texts), bundle["word_vec"].transform(texts)]
    )
    X_all = hstack([X_tfidf, csr_matrix(dense)])

    p_dummy = np.ones(len(texts), dtype=np.float64)  # always-error baseline
    p_base = bundle["base_lr"].predict_proba(X_tfidf)[:, 1]
    margin_col = rag_f[:, 6]
    oov_col = rag_f[:, 9]
    err_hit_col = rag_f[:, 12]
    p_rag_only = 1.0 / (1.0 + np.exp(-(3.0 * margin_col + 1.5 * oov_col + 2.0 * err_hit_col)))
    p_lr = bundle["rag_lr"].predict_proba(X_all)[:, 1]
    p_svc = bundle["rag_svc"].predict_proba(X_all)[:, 1]
    p_rf = bundle["rag_rf"].predict_proba(dense_raw)[:, 1]
    w = bundle["weights"]
    p_ens = w["rag_lr"] * p_lr + w["rag_svc"] * p_svc + w["rag_rf"] * p_rf

    return {
        "always_error_dummy": p_dummy,
        "tfidf_logreg_no_rag": p_base,
        "rag_similarity_only": p_rag_only,
        "rag_ml_logreg": p_lr,
        "rag_ml_linearsvc": p_svc,
        "rag_ml_rf": p_rf,
        "rag_ml_ensemble": p_ens,
    }


def eval_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = fp / max(1, fp + tn)
    return {
        "threshold": round(threshold, 3),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "f0_5": round(float(fbeta_score(y_true, preds, beta=0.5, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(set(y_true)) > 1 else 0.5,
        "fpr": round(float(fpr), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def format_table(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Model | Bal. Acc | ROC-AUC | Precision | Recall | F1 | F0.5 | FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results.items():
        lines.append(
            f"| `{name}` | {m['balanced_accuracy']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['f0_5']:.4f} | {m['fpr']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    rag = joblib.load(MODEL_DIR / "rag_index.joblib")
    bundle = joblib.load(MODEL_DIR / "sentence_models.joblib")
    threshold = float(bundle["default_threshold"])

    dev_balanced = read_jsonl(PROC_DIR / "dev_sentences_balanced.jsonl")
    dev_raw = read_jsonl(PROC_DIR / "dev_sentences_raw.jsonl")

    # Balanced paired evaluation (measure latency too)
    bal_texts = [r["text"] for r in dev_balanced]
    bal_y = np.array([r["label"] for r in dev_balanced], dtype=int)
    t0 = time.time()
    bal_probs = score_models(bal_texts, rag, bundle)
    latency_ms = ((time.time() - t0) / max(1, len(bal_texts))) * 1000.0

    bal_results = {
        name: eval_metrics(bal_y, probs, threshold=threshold if name == "rag_ml_ensemble" else 0.5)
        for name, probs in bal_probs.items()
    }

    # Raw dev split evaluation
    raw_texts = [r["text"] for r in dev_raw]
    raw_y = np.array([r["label"] for r in dev_raw], dtype=int)
    raw_probs = score_models(raw_texts, rag, bundle)
    raw_results = {
        name: eval_metrics(raw_y, probs, threshold=threshold if name == "rag_ml_ensemble" else 0.5)
        for name, probs in raw_probs.items()
    }

    # Collect qualitative examples from balanced dev set using the ensemble
    ens_p = bal_probs["rag_ml_ensemble"]
    examples: dict[str, list[dict[str, Any]]] = {"tp": [], "fp": [], "fn": [], "tn": []}
    for i, rec in enumerate(dev_balanced):
        pred = 1 if ens_p[i] >= threshold else 0
        bucket = (
            "tp" if (pred == 1 and rec["label"] == 1)
            else "fp" if (pred == 1 and rec["label"] == 0)
            else "fn" if (pred == 0 and rec["label"] == 1)
            else "tn"
        )
        if len(examples[bucket]) < 3:
            ev = rag.retrieve_evidence(rec["text"], top_k=1)
            examples[bucket].append(
                {
                    "text": rec["text"],
                    "true_label": rec["label"],
                    "prob_error": round(float(ens_p[i]), 4),
                    "reference": rec.get("reference"),
                    "top_rag_sim": ev[0]["similarity"] if ev else None,
                }
            )

    report_data = {
        "model_version": metadata["model_version"],
        "cv_tuned_threshold": threshold,
        "latency_ms_per_sentence_cpu": round(latency_ms, 2),
        "dev_balanced_184": bal_results,
        "dev_raw_100": raw_results,
        "examples": examples,
        "web_connected": False,
    }
    (EVAL_DIR / "metrics.json").write_text(
        json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        f"# Telugu Grammatical-Error Detection Evaluation — `{metadata['model_version']}`",
        "",
        f"- **Dataset:** {metadata['dataset']}",
        f"- **Train split:** {metadata['train_pairs']} pairs ({metadata['train_expanded_sentences']} expanded sentences, grouped by `pair_id`)",
        f"- **Held-out dev split:** 100 original pairs (84 error, 16 clean) → 184 balanced paired sentences (84 error, 100 clean)",
        f"- **Selected model:** `{metadata['selected_model']}` (threshold `{threshold}`, tuned strictly on train 5-fold CV)",
        f"- **CPU latency:** ~`{latency_ms:.2f} ms / sentence` (all models combined on batch)",
        "- **Integration status:** **NOT connected to `web/`** (requires domain evaluation on real government Telugu notices before integration).",
        "",
        "## 1. 5-Fold Stratified Group CV (Train Split Only)",
        "",
        "| Model | Bal. Acc | ROC-AUC | Precision | Recall | F1 | F0.5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in metadata["cv_results_5fold_grouped"].items():
        md.append(
            f"| `{name}` | {m['balanced_accuracy']:.4f} | {m['roc_auc']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['f0_5']:.4f} |"
        )
    md += [
        "",
        "## 2. Held-Out Balanced Dev Evaluation (`184` sentences: `84` error, `100` clean)",
        "",
        format_table(bal_results),
        "",
        "## 3. Held-Out Raw IndicGEC 2025 Dev Split (`100` sentences: `84` error, `16` clean)",
        "",
        format_table(raw_results),
        "",
        "## 4. Qualitative Sample Predictions (Balanced Dev)",
        "",
    ]
    for bname, title in (
        ("tp", "True Positives (Error correctly caught)"),
        ("fp", "False Positives (Clean sentence flagged)"),
        ("fn", "False Negatives (Error missed)"),
        ("tn", "True Negatives (Clean sentence passed)"),
    ):
        md.append(f"### {title}")
        for ex in examples[bname]:
            md.append(f"- `p(error)={ex['prob_error']}` · `{ex['text']}`")
        md.append("")

    md += [
        "## 5. Honest Limitations & Next Steps",
        "",
        "- **Small training corpus (599 pairs):** Low-resource GEC models trained on general IndicGEC prose will miss subtler syntactic/agreement errors and may over-flag formal government vocabulary.",
        "- **Domain shift:** IndicGEC 2025 Telugu consists mainly of short narrative/opinion sentences, whereas ClearDoc targets official Telangana/AP government notifications, G.O.s, and tables.",
        "- **Detection vs. generation:** This CPU-friendly RAG + ML model performs **sentence-level & word-level error detection** plus **RAG memory-backed correction hints** when a known error pattern matches. Full free-form neural Telugu *correction generation* (e.g., fine-tuning `IndicBART` or `mT5-small` as in the IndicGEC 2025 paper) should be done on a GPU (Colab/cloud) with augmented data.",
        "- **Do NOT connect to `web/` yet:** Before production use, collect a held-out reviewed government Telugu test set, calibrate the decision threshold for low false-positive rate (FPR), and expose `ml/inference.py` behind a versioned HTTP endpoint.",
    ]

    (EVAL_DIR / "EVALUATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("=== BALANCED DEV (184) ===")
    print(format_table(bal_results))
    print("\n=== RAW DEV (100) ===")
    print(format_table(raw_results))
    print(f"\nLatency: {latency_ms:.2f} ms/sentence | Report written to {EVAL_DIR / 'EVALUATION_REPORT.md'}")


if __name__ == "__main__":
    main()
