"""Telugu orthographic features, char n-gram LM, and leak-free RAG retrieval index.

Strictly independent of `web/`. Operates purely on Telugu Unicode text from `ml/data/`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TELUGU_WORD_RE = re.compile(r"[\u0C05-\u0C39\u0C58-\u0C5A][\u0C00-\u0C63\u0C66-\u0C7F]*")
MULTI_SPACE_RE = re.compile(r" {2,}")
SPACE_BEFORE_PUNCT_RE = re.compile(r" [.,;:?!]")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff]")
# Suspicious Telugu orthographic sequences:
# - consecutive vowel signs (matras U+0C3E..U+0C4C)
# - consecutive viramas/halants (U+0C4D U+0C4D)
# - orphan combining sign right after whitespace/start
DOUBLE_MATRA_RE = re.compile(r"[\u0C3E-\u0C4C]{2,}")
DOUBLE_HALANT_RE = re.compile(r"\u0C4D{2,}")
ORPHAN_SIGN_RE = re.compile(r"(?:^|\s)[\u0C3E-\u0C4D\u0C01-\u0C03]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
MISSING_END_PUNCT_RE = re.compile(r"[^.?!\u0964]$")


def extract_orthographic_features(texts: list[str]) -> np.ndarray:
    """Extract language-specific Telugu orthographic, spacing, and punctuation signals."""
    rows: list[list[float]] = []
    for raw in texts:
        t = raw.strip()
        length = max(1, len(t))
        words = TELUGU_WORD_RE.findall(t)
        n_words = max(1, len(words))
        avg_word_len = sum(len(w) for w in words) / n_words
        max_word_len = max((len(w) for w in words), default=0)

        # Telugu script composition
        n_halant = t.count("\u0C4D")
        n_anusvara = t.count("\u0C02")
        n_matra = sum(1 for ch in t if 0x0C3E <= ord(ch) <= 0x0C4C)
        n_zw = len(ZERO_WIDTH_RE.findall(t))
        n_multi_space = len(MULTI_SPACE_RE.findall(raw))
        n_space_punct = len(SPACE_BEFORE_PUNCT_RE.findall(raw))
        n_dbl_matra = len(DOUBLE_MATRA_RE.findall(t))
        n_dbl_halant = len(DOUBLE_HALANT_RE.findall(t))
        n_orphan = len(ORPHAN_SIGN_RE.findall(t))
        n_ascii = len(ASCII_LETTER_RE.findall(t))
        missing_end_p = 1.0 if MISSING_END_PUNCT_RE.search(t) else 0.0
        n_commas = t.count(",")
        # Single/double char Telugu word fragments (often split-word errors like "ఎలెక్ ట్రి")
        n_short_frags = sum(1 for w in words if len(w) <= 2)

        rows.append(
            [
                len(t) / 100.0,
                n_words / 20.0,
                avg_word_len,
                max_word_len / 15.0,
                n_halant / length,
                n_anusvara / length,
                n_matra / length,
                float(n_zw),
                float(n_multi_space),
                float(n_space_punct),
                float(n_dbl_matra),
                float(n_dbl_halant),
                float(n_orphan),
                n_ascii / length,
                missing_end_p,
                n_commas / n_words,
                n_short_frags / n_words,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


ORTHO_FEATURE_NAMES = [
    "char_len_scaled",
    "word_count_scaled",
    "avg_word_len",
    "max_word_len_scaled",
    "halant_ratio",
    "anusvara_ratio",
    "matra_ratio",
    "zero_width_count",
    "multi_space_count",
    "space_before_punct_count",
    "double_matra_count",
    "double_halant_count",
    "orphan_combining_count",
    "ascii_ratio",
    "missing_end_punct",
    "comma_per_word",
    "short_fragment_ratio",
]


class CharNGramLM:
    """Smoothed Telugu character 3/4-gram log-probability anomaly model fit on clean text."""

    def __init__(self, n: int = 4) -> None:
        self.n = n
        self.ngram_counts: Counter[str] = Counter()
        self.context_counts: Counter[str] = Counter()
        self.vocab_size = 1

    def fit(self, clean_texts: list[str]) -> "CharNGramLM":
        chars: set[str] = set()
        for t in clean_texts:
            padded = "^" * (self.n - 1) + t.strip() + "$"
            chars.update(padded)
            for i in range(len(padded) - self.n + 1):
                ng = padded[i : i + self.n]
                ctx = ng[:-1]
                self.ngram_counts[ng] += 1
                self.context_counts[ctx] += 1
        self.vocab_size = max(2, len(chars))
        return self

    def score_text(self, text: str) -> tuple[float, float]:
        """Return (mean_neg_log_prob, max_token_neg_log_prob) — higher = more anomalous."""
        t = text.strip()
        if not t:
            return 0.0, 0.0
        padded = "^" * (self.n - 1) + t + "$"
        alpha = 0.25
        nlls: list[float] = []
        for i in range(len(padded) - self.n + 1):
            ng = padded[i : i + self.n]
            ctx = ng[:-1]
            c_ng = self.ngram_counts.get(ng, 0)
            c_ctx = self.context_counts.get(ctx, 0)
            prob = (c_ng + alpha) / (c_ctx + alpha * self.vocab_size)
            nlls.append(-math.log(prob))
        mean_nll = sum(nlls) / max(1, len(nlls))

        # Worst single word anomaly
        worst_word_nll = 0.0
        for w in TELUGU_WORD_RE.findall(t):
            if len(w) < 3:
                continue
            wp = "^" * (self.n - 1) + w + "$"
            wnlls = []
            for i in range(len(wp) - self.n + 1):
                ng = wp[i : i + self.n]
                ctx = ng[:-1]
                c_ng = self.ngram_counts.get(ng, 0)
                c_ctx = self.context_counts.get(ctx, 0)
                wnlls.append(-math.log((c_ng + alpha) / (c_ctx + alpha * self.vocab_size)))
            if wnlls:
                wmean = sum(wnlls) / len(wnlls)
                if wmean > worst_word_nll:
                    worst_word_nll = wmean
        return mean_nll, worst_word_nll

    def word_anomaly_score(self, word: str) -> float:
        if len(word) < 2:
            return 0.0
        wp = "^" * (self.n - 1) + word + "$"
        alpha = 0.25
        total = 0.0
        cnt = 0
        for i in range(len(wp) - self.n + 1):
            ng = wp[i : i + self.n]
            ctx = ng[:-1]
            prob = (self.ngram_counts.get(ng, 0) + alpha) / (
                self.context_counts.get(ctx, 0) + alpha * self.vocab_size
            )
            total += -math.log(prob)
            cnt += 1
        return total / max(1, cnt)


class TeluguRagIndex:
    """In-memory RAG retrieval index over clean reference sentences and error->fix memory.

    Must be fit ONLY on the training split (or current CV train fold) to prevent leakage.
    """

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        self.word_vec = TfidfVectorizer(
            token_pattern=TELUGU_WORD_RE.pattern, ngram_range=(1, 2), min_df=1, sublinear_tf=True
        )
        self.clean_texts: list[str] = []
        self.err_texts: list[str] = []
        self.err_outputs: list[str] = []
        self.err_edits: list[list[dict[str, Any]]] = []
        self.clean_vocab: Counter[str] = Counter()
        self.error_src_vocab: Counter[str] = Counter()
        self.err_token_map: dict[str, str] = {}  # exact known typo -> most frequent correction
        self.char_lm = CharNGramLM(n=4)
        self.clean_char_mat = None
        self.err_char_mat = None
        self.clean_word_mat = None
        self.err_word_mat = None

    def fit(self, pair_records: list[dict[str, Any]]) -> "TeluguRagIndex":
        self.clean_texts = []
        self.err_texts = []
        self.err_outputs = []
        self.err_edits = []
        self.clean_vocab = Counter()
        self.error_src_vocab = Counter()
        typo_counts: dict[str, Counter[str]] = {}

        for rec in pair_records:
            clean = rec["output_text"]
            self.clean_texts.append(clean)
            for w in TELUGU_WORD_RE.findall(clean):
                self.clean_vocab[w] += 1
            if rec["has_error"]:
                err = rec["input_text"]
                self.err_texts.append(err)
                self.err_outputs.append(clean)
                edits = rec.get("edits", [])
                self.err_edits.append(edits)
                for e in edits:
                    s_tok = e.get("src_span", "").strip()
                    t_tok = e.get("tgt_span", "").strip()
                    # Track clean 1-word -> 1-word replacement pairs from train fold
                    if s_tok and t_tok and " " not in s_tok and " " not in t_tok and s_tok != t_tok:
                        self.error_src_vocab[s_tok] += 1
                        typo_counts.setdefault(s_tok, Counter())[t_tok] += 1

        # Keep typo map ONLY when the erroneous token is rarer in clean text than error text
        self.err_token_map = {}
        for bad_tok, counter in typo_counts.items():
            best_fix, fix_cnt = counter.most_common(1)[0]
            if self.clean_vocab.get(bad_tok, 0) <= fix_cnt:
                self.err_token_map[bad_tok] = best_fix

        all_corpus = self.clean_texts + self.err_texts
        self.char_vec.fit(all_corpus)
        self.word_vec.fit(all_corpus)
        self.char_lm.fit(self.clean_texts)

        self.clean_char_mat = self.char_vec.transform(self.clean_texts)
        self.clean_word_mat = self.word_vec.transform(self.clean_texts)
        if self.err_texts:
            self.err_char_mat = self.char_vec.transform(self.err_texts)
            self.err_word_mat = self.word_vec.transform(self.err_texts)
        return self

    def extract_rag_features(
        self, texts: list[str], exclude_exact_pair_texts: bool = False
    ) -> np.ndarray:
        """Compute retrieval-augmented anomaly features for each text."""
        q_char = self.char_vec.transform(texts)
        q_word = self.word_vec.transform(texts)

        sim_clean_char = cosine_similarity(q_char, self.clean_char_mat)
        sim_clean_word = cosine_similarity(q_word, self.clean_word_mat)
        if self.err_char_mat is not None:
            sim_err_char = cosine_similarity(q_char, self.err_char_mat)
            sim_err_word = cosine_similarity(q_word, self.err_word_mat)
        else:
            sim_err_char = np.zeros((len(texts), 1), dtype=np.float32)
            sim_err_word = np.zeros((len(texts), 1), dtype=np.float32)

        feats: list[list[float]] = []
        for i, text in enumerate(texts):
            sc = sim_clean_char[i].copy()
            sw = sim_clean_word[i].copy()
            se = sim_err_char[i].copy()
            sew = sim_err_word[i].copy()

            # During in-fold diagnostics, optionally mask exact self-matches
            if exclude_exact_pair_texts:
                for j, ct in enumerate(self.clean_texts):
                    if ct == text:
                        sc[j] = 0.0
                        sw[j] = 0.0
                for j, et in enumerate(self.err_texts):
                    if et == text:
                        se[j] = 0.0
                        sew[j] = 0.0

            k = min(self.top_k, len(sc))
            top_sc = float(np.max(sc)) if len(sc) else 0.0
            mean_sc = float(np.mean(np.sort(sc)[-k:])) if len(sc) else 0.0
            top_sw = float(np.max(sw)) if len(sw) else 0.0

            ke = min(self.top_k, len(se))
            top_se = float(np.max(se)) if len(se) else 0.0
            mean_se = float(np.mean(np.sort(se)[-ke:])) if len(se) else 0.0
            top_sew = float(np.max(sew)) if len(sew) else 0.0

            words = TELUGU_WORD_RE.findall(text)
            n_words = max(1, len(words))
            oov_count = sum(1 for w in words if w not in self.clean_vocab)
            known_err_hits = sum(1 for w in words if w in self.err_token_map)
            rare_count = sum(1 for w in words if self.clean_vocab.get(w, 0) <= 1)

            mean_nll, worst_nll = self.char_lm.score_text(text)

            feats.append(
                [
                    top_sc,
                    mean_sc,
                    top_sw,
                    top_se,
                    mean_se,
                    top_sew,
                    top_se - top_sc,  # RAG similarity margin (>0 favors error)
                    mean_se - mean_sc,
                    top_sew - top_sw,
                    oov_count / n_words,
                    rare_count / n_words,
                    float(known_err_hits),
                    known_err_hits / n_words,
                    mean_nll,
                    worst_nll,
                ]
            )
        return np.asarray(feats, dtype=np.float32)

    def retrieve_evidence(self, text: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve closest known Telugu error->correction examples from train memory."""
        if not self.err_texts:
            return []
        q_char = self.char_vec.transform([text])
        sims = cosine_similarity(q_char, self.err_char_mat)[0]
        order = np.argsort(sims)[::-1][:top_k]
        evidence: list[dict[str, Any]] = []
        for idx in order:
            score = float(sims[idx])
            if score < 0.05:
                continue
            evidence.append(
                {
                    "similarity": round(score, 4),
                    "erroneous_example": self.err_texts[idx],
                    "corrected_example": self.err_outputs[idx],
                    "edits": self.err_edits[idx][:3],
                }
            )
        return evidence

    def lookup_known_word_fixes(self, text: str) -> list[dict[str, Any]]:
        """Return exact 0-based Unicode spans where a word matches train RAG typo memory."""
        hits: list[dict[str, Any]] = []
        for m in TELUGU_WORD_RE.finditer(text):
            w = m.group(0)
            if w in self.err_token_map:
                hits.append(
                    {
                        "start_offset": m.start(),
                        "end_offset": m.end(),
                        "original_text": w,
                        "proposed_correction": self.err_token_map[w],
                        "source": "rag_error_memory",
                    }
                )
        return hits


RAG_FEATURE_NAMES = [
    "rag_max_sim_clean_char",
    "rag_mean_sim_clean_char",
    "rag_max_sim_clean_word",
    "rag_max_sim_err_char",
    "rag_mean_sim_err_char",
    "rag_max_sim_err_word",
    "rag_margin_max_char",
    "rag_margin_mean_char",
    "rag_margin_max_word",
    "rag_oov_word_ratio",
    "rag_rare_word_ratio",
    "rag_known_err_token_hits",
    "rag_known_err_token_ratio",
    "char_lm_mean_nll",
    "char_lm_worst_word_nll",
]
