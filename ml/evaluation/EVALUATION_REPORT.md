# Telugu Grammatical-Error Detection Evaluation — `telugu_ged_rag_v1`

- **Dataset:** IndicGEC 2025 (BHASHA 2025 Shared Task 1) — Telugu only
- **Train split:** 599 pairs (1151 expanded sentences, grouped by `pair_id`)
- **Held-out dev split:** 100 original pairs (84 error, 16 clean) → 184 balanced paired sentences (84 error, 100 clean)
- **Selected model:** `rag_ml_ensemble` (threshold `0.43`, tuned strictly on train 5-fold CV)
- **CPU latency:** ~`1.46 ms / sentence` (all models combined on batch)
- **Integration status:** **NOT connected to `web/`** (requires domain evaluation on real government Telugu notices before integration).

## 1. 5-Fold Stratified Group CV (Train Split Only)

| Model | Bal. Acc | ROC-AUC | Precision | Recall | F1 | F0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `majority_dummy` | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `tfidf_logreg_no_rag` | 0.7074 | 0.7791 | 0.7083 | 0.6685 | 0.6878 | 0.6999 |
| `rag_similarity_only` | 0.5396 | 0.7047 | 0.5009 | 0.9656 | 0.6597 | 0.5543 |
| `rag_ml_logreg` | 0.7325 | 0.8083 | 0.7495 | 0.6721 | 0.7087 | 0.7326 |
| `rag_ml_linearsvc` | 0.7252 | 0.8062 | 0.7474 | 0.6540 | 0.6976 | 0.7267 |
| `rag_ml_rf` | 0.7049 | 0.7800 | 0.7395 | 0.6069 | 0.6667 | 0.7085 |
| `rag_ml_ensemble` | 0.7366 | 0.8085 | 0.7582 | 0.6703 | 0.7115 | 0.7388 |

## 2. Held-Out Balanced Dev Evaluation (`184` sentences: `84` error, `100` clean)

| Model | Bal. Acc | ROC-AUC | Precision | Recall | F1 | F0.5 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_error_dummy` | 0.5000 | 0.5000 | 0.4565 | 1.0000 | 0.6269 | 0.5122 | 1.0000 |
| `tfidf_logreg_no_rag` | 0.5917 | 0.6367 | 0.6512 | 0.3333 | 0.4409 | 0.5469 | 0.1500 |
| `rag_similarity_only` | 0.5302 | 0.6255 | 0.4731 | 0.9405 | 0.6295 | 0.5253 | 0.8800 |
| `rag_ml_logreg` | 0.6174 | 0.6762 | 0.6667 | 0.4048 | 0.5037 | 0.5903 | 0.1700 |
| `rag_ml_linearsvc` | 0.6074 | 0.6705 | 0.6415 | 0.4048 | 0.4964 | 0.5743 | 0.1900 |
| `rag_ml_rf` | 0.5886 | 0.6514 | 0.6250 | 0.3571 | 0.4545 | 0.5435 | 0.1800 |
| `rag_ml_ensemble` | 0.6538 | 0.6739 | 0.6571 | 0.5476 | 0.5974 | 0.6319 | 0.2400 |

## 3. Held-Out Raw IndicGEC 2025 Dev Split (`100` sentences: `84` error, `16` clean)

| Model | Bal. Acc | ROC-AUC | Precision | Recall | F1 | F0.5 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_error_dummy` | 0.5000 | 0.5000 | 0.8400 | 1.0000 | 0.9130 | 0.8678 | 1.0000 |
| `tfidf_logreg_no_rag` | 0.4792 | 0.4754 | 0.8235 | 0.3333 | 0.4746 | 0.6364 | 0.3750 |
| `rag_similarity_only` | 0.5015 | 0.6949 | 0.8404 | 0.9405 | 0.8876 | 0.8587 | 0.9375 |
| `rag_ml_logreg` | 0.5461 | 0.5826 | 0.8718 | 0.4048 | 0.5528 | 0.7083 | 0.3125 |
| `rag_ml_linearsvc` | 0.5461 | 0.5781 | 0.8718 | 0.4048 | 0.5528 | 0.7083 | 0.3125 |
| `rag_ml_rf` | 0.5536 | 0.6570 | 0.8824 | 0.3571 | 0.5085 | 0.6818 | 0.2500 |
| `rag_ml_ensemble` | 0.6176 | 0.6042 | 0.9020 | 0.5476 | 0.6815 | 0.7986 | 0.3125 |

## 4. Qualitative Sample Predictions (Balanced Dev)

### True Positives (Error correctly caught)
- `p(error)=0.7195` · `అంతా ఎలెక్ ట్రి స్రీన్లలో చూసే ప్రపంచ నిజమొ కాదో తెలియని సందేహాలతో దానిపై నమ్మకం పోతోంది.`
- `p(error)=0.8407` · `సోషల్ మీడియా ఒకరకంగా హాని చేయాలనుకున్నా దాని వెనుక ఉన్నది కూడా సామాన్య మనుషులే అదీ మనము ఆ సమాజంలోనే ఉన్నాం.`
- `p(error)=0.4402` · `సోషల్ మీడియాలో జరిగే ప్రతి మంచీ, చెడూ అది అందిరి భాధ్యత.`

### False Positives (Clean sentence flagged)
- `p(error)=0.567` · `అదుపులో ఉన్నంత వరకు ఎలాంటి హాని జరగదు.`
- `p(error)=0.677` · `సోషల్ మీడియా ఒకరకంగా హాని చేయాలనుకున్నా, దాని వెనుక ఉన్నవారు కూడా సామాన్య మనుషులే, అదీ మనం ఆ సమాజంలోనే ఉన్నాం.`
- `p(error)=0.6837` · `ఒక చారిత్రక ప్రదేశాన్ని సందర్శించండి`

### False Negatives (Error missed)
- `p(error)=0.1994` · `వాటికి మన ఏ ప్రవర్తన చూపుతమొ దాన్ని బట్టి ఈ సమాజం బాగుపడుతుంది.`
- `p(error)=0.1622` · `అందులో భాగంగాానే కొన్ని రోజుల క్రితం నేను లక్నోకి వెళ్ళాను.`
- `p(error)=0.3032` · `లక్నో చేరుకునేసరికి సమయం ఎనిమిది అయ్యింది.`

### True Negatives (Clean sentence passed)
- `p(error)=0.2375` · `అంతా ఎలక్ట్రిక్ స్క్రీన్‌లలో చూసే ప్రపంచం నిజమో కాదో తెలియని సందేహాలతో దానిపై నమ్మకం పోతుంది.`
- `p(error)=0.2611` · `సోషల్ మీడియాలో జరిగే ప్రతి మంచీ, చెడూ అది అందరి బాధ్యత.`
- `p(error)=0.1693` · `వాటికి మన ఏ ప్రవర్తన చూపుతామో దాన్ని బట్టి ఈ సమాజం బాగుపడుతుంది.`

## 5. Honest Limitations & Next Steps

- **Small training corpus (599 pairs):** Low-resource GEC models trained on general IndicGEC prose will miss subtler syntactic/agreement errors and may over-flag formal government vocabulary.
- **Domain shift:** IndicGEC 2025 Telugu consists mainly of short narrative/opinion sentences, whereas ClearDoc targets official Telangana/AP government notifications, G.O.s, and tables.
- **Detection vs. generation:** This CPU-friendly RAG + ML model performs **sentence-level & word-level error detection** plus **RAG memory-backed correction hints** when a known error pattern matches. Full free-form neural Telugu *correction generation* (e.g., fine-tuning `IndicBART` or `mT5-small` as in the IndicGEC 2025 paper) should be done on a GPU (Colab/cloud) with augmented data.
- **Do NOT connect to `web/` yet:** Before production use, collect a held-out reviewed government Telugu test set, calibrate the decision threshold for low false-positive rate (FPR), and expose `ml/inference.py` behind a versioned HTTP endpoint.
