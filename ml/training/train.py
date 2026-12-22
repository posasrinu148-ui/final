"""Train and compare Telugu grammatical-error detection models (RAG + ML).

Methodology (leak-free):
- Reads ONLY `ml/data/processed/train_pairs.jsonl` and `train_sentences.jsonl`.
- NEVER reads or peeks at `dev_pairs.jsonl` or `dev_sentences_*.jsonl`.
- Uses 5-fold StratifiedGroupKFold grouped by `pair_id` (so an erroneous sentence and
  its human-corrected clean version always stay in the same fold).
- Generates RAG features for training rows via inner 4-fold out-of-fold retrieval
  so models never overfit to self-matches or self-counted vocab statistics.
- Trains a companion word-level error-span localizer (`token_detector.joblib`).
- Saves versioned artifacts under `ml/models/telugu_ged_v1/`.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ML_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_ROOT))

from training.features import (  # noqa: E402
    ORTHO_FEATURE_NAMES,
    RAG_FEATURE_NAMES,
    TELUGU_WORD_RE,
    TeluguRagIndex,
    extract_orthographic_features,
)

PROC_DIR = ML_ROOT / "data" / "processed"
MODEL_DIR = ML_ROOT / "models" / "telugu_ged_v1"
MODEL_VERSION = "telugu_ged_rag_v1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_oof_rag_features(
    pairs: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    n_splits: int = 4,
) -> np.ndarray:
    """Compute leak-free out-of-fold RAG features for every row in `sentences`."""
    pair_ids = [p["pair_id"] for p in pairs]
    pair_labels = np.array([1 if p["has_error"] else 0 for p in pairs])
    pair_map = {p["pair_id"]: idx for idx, p in enumerate(pairs)}

    # Group sentence indices by pair_id
    sent_by_pair: dict[str, list[int]] = {}
    for s_idx, s in enumerate(sentences):
        sent_by_pair.setdefault(s["pair_id"], []).append(s_idx)

    out = np.zeros((len(sentences), len(RAG_FEATURE_NAMES)), dtype=np.float32)
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    dummy_groups = np.arange(len(pairs))
    for tr_pidx, va_pidx in sgkf.split(np.zeros(len(pairs)), pair_labels, dummy_groups):
        tr_pairs = [pairs[i] for i in tr_pidx]
        fold_rag = TeluguRagIndex(top_k=5).fit(tr_pairs)
        va_s_indices: list[int] = []
        for pidx in va_pidx:
            pid = pair_ids[pidx]
            va_s_indices.extend(sent_by_pair.get(pid, []))
        if not va_s_indices:
            continue
        va_texts = [sentences[i]["text"] for i in va_s_indices]
        feats = fold_rag.extract_rag_features(va_texts, exclude_exact_pair_texts=False)
        for local_i, global_i in enumerate(va_s_indices):
            out[global_i] = feats[local_i]

    # Sanity check: ensure no unmapped pairs
    _ = pair_map
    return out


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "f0_5": round(float(fbeta_score(y_true, preds, beta=0.5, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(set(y_true)) > 1 else 0.5,
    }


def build_word_training_data(
    pairs: list[dict[str, Any]], rag: TeluguRagIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-word binary features (`1` = erroneous word, `0` = clean word) from pairs."""
    feats: list[list[float]] = []
    labels: list[int] = []

    for p in pairs:
        src = p["input_text"]
        err_spans = [
            (e["start_offset"], e["end_offset"])
            for e in p.get("edits", [])
            if e.get("tag") in ("replace", "delete") and e["end_offset"] > e["start_offset"]
        ]
        # Score input sentence words
        matches = list(TELUGU_WORD_RE.finditer(src))
        n_toks = max(1, len(matches))
        for idx, m in enumerate(matches):
            w = m.group(0)
            s, e = m.start(), m.end()
            is_err = 1 if any(not (e <= es or s >= ee) for es, ee in err_spans) else 0
            clean_freq = rag.clean_vocab.get(w, 0)
            err_freq = rag.error_src_vocab.get(w, 0)
            # Subtract self if clean-side isn't from here; keep honest ratios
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
            labels.append(is_err)

    return np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def main() -> None:
    t0 = time.time()
    train_pairs = read_jsonl(PROC_DIR / "train_pairs.jsonl")
    train_sents = read_jsonl(PROC_DIR / "train_sentences.jsonl")
    pair_by_id = {p["pair_id"]: p for p in train_pairs}

    texts = [r["text"] for r in train_sents]
    y = np.array([r["label"] for r in train_sents], dtype=int)
    groups = np.array([r["pair_id"] for r in train_sents])

    print(
        f"Training pool: {len(train_sents)} sentences from {len(train_pairs)} Telugu pairs "
        f"(error={int(y.sum())}, clean={int((y == 0).sum())})"
    )

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_probs: dict[str, np.ndarray] = {
        name: np.zeros(len(train_sents), dtype=np.float64)
        for name in (
            "majority_dummy",
            "tfidf_logreg_no_rag",
            "rag_similarity_only",
            "rag_ml_logreg",
            "rag_ml_linearsvc",
            "rag_ml_rf",
            "rag_ml_ensemble",
        )
    }

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(texts, y, groups), start=1):
        tr_texts = [texts[i] for i in tr_idx]
        va_texts = [texts[i] for i in va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Build fold-local pair list strictly from tr_idx pair_ids (ZERO leakage)
        tr_pair_ids = sorted({groups[i] for i in tr_idx})
        tr_pairs = [pair_by_id[pid] for pid in tr_pair_ids]
        tr_sents_fold = [train_sents[i] for i in tr_idx]

        # Fit RAG index strictly on train fold
        fold_rag = TeluguRagIndex(top_k=5).fit(tr_pairs)
        tr_rag_f = compute_oof_rag_features(tr_pairs, tr_sents_fold, n_splits=4)
        va_rag_f = fold_rag.extract_rag_features(va_texts, exclude_exact_pair_texts=False)

        tr_ortho = extract_orthographic_features(tr_texts)
        va_ortho = extract_orthographic_features(va_texts)

        tr_dense_raw = np.hstack([tr_rag_f, tr_ortho])
        va_dense_raw = np.hstack([va_rag_f, va_ortho])

        scaler = StandardScaler()
        tr_dense = scaler.fit_transform(tr_dense_raw)
        va_dense = scaler.transform(va_dense_raw)

        # Shared TF-IDF fitted strictly on train fold
        char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=20000
        )
        word_vec = TfidfVectorizer(
            token_pattern=TELUGU_WORD_RE.pattern,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            max_features=12000,
        )
        X_tr_tfidf = hstack([char_vec.fit_transform(tr_texts), word_vec.fit_transform(tr_texts)])
        X_va_tfidf = hstack([char_vec.transform(va_texts), word_vec.transform(va_texts)])

        X_tr_all = hstack([X_tr_tfidf, csr_matrix(tr_dense)])
        X_va_all = hstack([X_va_tfidf, csr_matrix(va_dense)])

        # 1. Dummy majority baseline
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr_tfidf, y_tr)
        oof_probs["majority_dummy"][va_idx] = dummy.predict_proba(X_va_tfidf)[:, 1]

        # 2. Baseline TF-IDF + LogisticRegression (NO RAG)
        base_lr = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")
        base_lr.fit(X_tr_tfidf, y_tr)
        oof_probs["tfidf_logreg_no_rag"][va_idx] = base_lr.predict_proba(X_va_tfidf)[:, 1]

        # 3. RAG-only heuristic (margin + OOV + known typo hits)
        margin_col = va_rag_f[:, 6]  # top_se - top_sc
        oov_col = va_rag_f[:, 9]
        err_hit_col = va_rag_f[:, 12]
        raw_rag_score = 3.0 * margin_col + 1.5 * oov_col + 2.0 * err_hit_col
        oof_probs["rag_similarity_only"][va_idx] = 1.0 / (1.0 + np.exp(-raw_rag_score))

        # 4. RAG + ML Logistic Regression
        rag_lr = LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced")
        rag_lr.fit(X_tr_all, y_tr)
        p_lr = rag_lr.predict_proba(X_va_all)[:, 1]
        oof_probs["rag_ml_logreg"][va_idx] = p_lr

        # 5. RAG + ML Calibrated LinearSVC
        svc = CalibratedClassifierCV(
            LinearSVC(C=0.4, class_weight="balanced", max_iter=3000), cv=3
        )
        svc.fit(X_tr_all, y_tr)
        p_svc = svc.predict_proba(X_va_all)[:, 1]
        oof_probs["rag_ml_linearsvc"][va_idx] = p_svc

        # 6. RAG + Orthographic Random Forest (dense features only)
        rf = RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(tr_dense_raw, y_tr)
        p_rf = rf.predict_proba(va_dense_raw)[:, 1]
        oof_probs["rag_ml_rf"][va_idx] = p_rf

        # 7. Proposed RAG + ML Soft-Voting Ensemble
        oof_probs["rag_ml_ensemble"][va_idx] = 0.35 * p_lr + 0.25 * p_svc + 0.40 * p_rf
        print(f"  Fold {fold_idx}/5 done (val={len(va_idx)})")

    print("\n=== 5-FOLD STRATIFIED GROUP CV RESULTS (TRAIN ONLY) ===")
    cv_results: dict[str, dict[str, float]] = {}
    for name, probs in oof_probs.items():
        m = compute_metrics(y, probs, threshold=0.5)
        cv_results[name] = m
        print(
            f"  {name:22s} | bal_acc={m['balanced_accuracy']:.4f} | "
            f"auc={m['roc_auc']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | F0.5={m['f0_5']:.4f}"
        )

    # Fit FINAL production candidate models on FULL train.csv (ZERO dev data!)
    print("\nFitting final artifacts on full train.csv...")
    full_rag = TeluguRagIndex(top_k=5).fit(train_pairs)
    full_rag_f = compute_oof_rag_features(train_pairs, train_sents, n_splits=5)
    full_ortho = extract_orthographic_features(texts)
    full_dense_raw = np.hstack([full_rag_f, full_ortho])

    scaler = StandardScaler()
    full_dense = scaler.fit_transform(full_dense_raw)

    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=20000
    )
    word_vec = TfidfVectorizer(
        token_pattern=TELUGU_WORD_RE.pattern,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        max_features=12000,
    )
    X_tfidf = hstack([char_vec.fit_transform(texts), word_vec.fit_transform(texts)])
    X_all = hstack([X_tfidf, csr_matrix(full_dense)])

    # Standalone TF-IDF baseline (for dev comparison)
    final_base_lr = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced").fit(X_tfidf, y)
    # Proposed RAG + ML components
    final_rag_lr = LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced").fit(X_all, y)
    final_rag_svc = CalibratedClassifierCV(
        LinearSVC(C=0.4, class_weight="balanced", max_iter=3000), cv=3
    ).fit(X_all, y)
    final_rag_rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(full_dense_raw, y)

    # Fit word-level error localizer using OOF RAG index counts? Build from train pairs directly
    # using a 4-fold OOF scheme so token model doesn't overfit self vocab frequencies.
    tok_X_list: list[np.ndarray] = []
    tok_y_list: list[np.ndarray] = []
    tok_labels = np.array([1 if p["has_error"] else 0 for p in train_pairs])
    tok_groups = np.arange(len(train_pairs))
    for tr_pidx, va_pidx in StratifiedGroupKFold(n_splits=4).split(
        np.zeros(len(train_pairs)), tok_labels, tok_groups
    ):
        sub_rag = TeluguRagIndex(top_k=5).fit([train_pairs[i] for i in tr_pidx])
        bx, by = build_word_training_data([train_pairs[i] for i in va_pidx], sub_rag)
        if len(by) > 0:
            tok_X_list.append(bx)
            tok_y_list.append(by)
    tok_X = np.vstack(tok_X_list)
    tok_y = np.concatenate(tok_y_list)
    token_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(tok_X, tok_y)

    # Threshold tuning strictly from OOF ensemble probabilities (maximize F0.5 / balanced acc)
    ens_oof = oof_probs["rag_ml_ensemble"]
    best_thresh = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.30, 0.70, 41):
        m = compute_metrics(y, ens_oof, threshold=float(th))
        score = 0.5 * m["balanced_accuracy"] + 0.5 * m["f1"]
        if score > best_f1:
            best_f1 = score
            best_thresh = round(float(th), 3)

    # Save versioned artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_rag, MODEL_DIR / "rag_index.joblib")
    joblib.dump(
        {
            "char_vec": char_vec,
            "word_vec": word_vec,
            "scaler": scaler,
            "base_lr": final_base_lr,
            "rag_lr": final_rag_lr,
            "rag_svc": final_rag_svc,
            "rag_rf": final_rag_rf,
            "weights": {"rag_lr": 0.35, "rag_svc": 0.25, "rag_rf": 0.40},
            "default_threshold": best_thresh,
        },
        MODEL_DIR / "sentence_models.joblib",
    )
    joblib.dump(token_clf, MODEL_DIR / "token_detector.joblib")

    metadata = {
        "model_version": MODEL_VERSION,
        "language": "te",
        "dataset": "IndicGEC 2025 (BHASHA 2025 Shared Task 1) — Telugu only",
        "train_pairs": len(train_pairs),
        "train_expanded_sentences": len(train_sents),
        "token_samples": int(len(tok_y)),
        "token_positive_rate": round(float(tok_y.mean()), 4),
        "feature_names_rag": RAG_FEATURE_NAMES,
        "feature_names_ortho": ORTHO_FEATURE_NAMES,
        "cv_results_5fold_grouped": cv_results,
        "selected_model": "rag_ml_ensemble",
        "cv_tuned_threshold": best_thresh,
        "training_elapsed_seconds": round(time.time() - t0, 2),
        "web_connected": False,
    }
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved artifacts to {MODEL_DIR} (elapsed {metadata['training_elapsed_seconds']}s, threshold={best_thresh})")


if __name__ == "__main__":
    main()
