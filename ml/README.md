# ClearDoc — `ml/` (Telugu RAG + ML Grammatical-Error Detection)

Independent machine learning workspace for **Telugu (`te`)** grammatical and orthographic error detection using **Retrieval-Augmented Generation/Detection (RAG) + Machine Learning**.

> **Isolation rule:** `ml/` is **NOT connected to `web/`**, and `web/` does not import or load anything from `ml/`.
> Only **Telugu (`te`)** data from `IndicGEC 2025` is extracted and trained here (`Bangla`, `Hindi`, `Malayalam`, and `Tamil` from the zip were excluded).

## Structure

```text
ml/
├── README.md
├── INFERENCE_CONTRACT.md          # Versioned future boundary with web/
├── requirements.txt               # Isolated Python 3.13 ML dependencies
├── inference.py                   # Standalone CLI & Python API (telugu_ged_rag_v1)
├── data/
│   ├── raw/indicgec2025_telugu/   # Extracted Telugu train.csv (599) & dev.csv (100) — gitignored
│   ├── processed/                 # Leak-free JSONL pairs, spans, RAG corpus — gitignored
│   └── reviewed/                  # Reserved for future human-reviewed govt Telugu set
├── training/
│   ├── prepare_data.py            # Parallel pair extraction, edit diffs, zero-overlap check
│   ├── features.py                # Telugu orthographic features, 4-gram char LM, RAG index
│   └── train.py                   # 5-fold StratifiedGroupKFold + OOF RAG + ensemble trainer
├── evaluation/
│   ├── evaluate.py                # Untouched dev evaluation (balanced 184 & raw 100)
│   ├── metrics.json               # Full evaluation metrics + confusion matrices
│   └── EVALUATION_REPORT.md       # Complete benchmark report & honest limitations
└── models/
    └── telugu_ged_v1/             # Saved versioned artifacts (gitignored)
        ├── rag_index.joblib
        ├── sentence_models.joblib
        ├── token_detector.joblib
        └── metadata.json
```

## Architecture (`telugu_ged_rag_v1`)

1. **Leak-free RAG Retrieval Index (`TeluguRagIndex`, train split only):**
   - Character `(2–5)` + Word `(1–2)` TF-IDF retrieval over human-verified clean Telugu sentences and `(erroneous, corrected)` pairs.
   - Outputs retrieval similarity features (`max/mean` clean vs. error cosine similarity & margins), OOV/rare-word ratios, known typo-memory hits, and a smoothed Telugu character 4-gram language model anomaly score.
   - Training rows use **nested out-of-fold RAG features** so classifiers never overfit to self-matches or self-counted vocabulary stats.
2. **Telugu Orthographic & Script Features:** word length/fragment ratios (catches split-word errors), halant/anusvara/matra ratios, double vowel-sign/halant checks, zero-width chars, spacing, punctuation, and ASCII ratio.
3. **Soft-Voting ML Ensemble:** Combines `LogisticRegression` (`0.35`), calibrated `LinearSVC` (`0.25`), and `RandomForestClassifier` (`0.40`) over sparse TF-IDF + scaled dense RAG/orthographic features.
4. **Word-Level Error-Span Localizer (`token_detector.joblib`):** Highlights likely erroneous Telugu words and proposes grounded fixes when matched in train RAG typo memory.

## Verified Results

- **5-Fold Stratified Group CV (train only, `1,151` sentences):**
  - `tfidf_logreg_no_rag`: Bal. Acc `0.7074`, ROC-AUC `0.7791`, F1 `0.6878`, F0.5 `0.6999`
  - **`rag_ml_ensemble`**: Bal. Acc **`0.7366`**, ROC-AUC **`0.8085`**, F1 **`0.7115`**, F0.5 **`0.7388`**
- **Held-Out Balanced Dev (`184` sentences: `84` error, `100` clean):**
  - `tfidf_logreg_no_rag`: Bal. Acc `0.5917`, ROC-AUC `0.6367`, F1 `0.4409`, F0.5 `0.5469`
  - **`rag_ml_ensemble`** (threshold `0.43`): Bal. Acc **`0.6538`**, ROC-AUC **`0.6739`**, F1 **`0.5974`**, F0.5 **`0.6319`**, FPR `0.2400`
- **Held-Out Raw IndicGEC 2025 Dev (`100` sentences: `84` error, `16` clean):**
  - **`rag_ml_ensemble`**: Bal. Acc **`0.6176`**, Precision **`0.9020`**, Recall **`0.5476`**, F1 **`0.6815`**, F0.5 **`0.7986`**
- **CPU inference latency:** `~1.46 ms / sentence`.

See [evaluation/EVALUATION_REPORT.md](evaluation/EVALUATION_REPORT.md) and [INFERENCE_CONTRACT.md](INFERENCE_CONTRACT.md).

## Reproducible Commands

```powershell
cd ml
.\.venv\Scripts\python.exe training\prepare_data.py
.\.venv\Scripts\python.exe training\train.py
.\.venv\Scripts\python.exe evaluation\evaluate.py
.\.venv\Scripts\python.exe inference.py "ఈయన స్వంబు మనువు యోక్క కొడుకు."
```

## Integration Status & Next Steps

- **Not connected to `web/`.** Before connecting:
  1. Build a small human-reviewed **government Telugu** test set in `data/reviewed/` to measure domain shift.
  2. Tune threshold for low false-positive rate (FPR) on official documents.
  3. Optionally fine-tune a generative seq2seq model (`IndicBART` / `mT5-small`) on a GPU for free-form Telugu sentence rewriting (this CPU model focuses on error detection + grounded RAG correction memory).
