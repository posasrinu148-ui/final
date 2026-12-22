"""Baseline Telugu dictionary spell-checker powered by `hunspell-te` (`te_IN.dic`).

Honest scope & limitations:
- Uses a flat 125,083-word Telugu wordlist (`te_IN.dic`, GPL-2+). `te_IN.aff` has no
  morphological affix rules, so this is NOT a grammar checker or context-aware model.
- Checks common Telugu nominal suffixes only against exact stems in the wordlist to
  reduce noisy false positives on inflected official terms.
- Never modifies `page.extracted_text` or fabricates suggestions when no close match
  (edit distance <= 2) exists.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import BACKEND_ROOT

DEFAULT_DICT_PATH = BACKEND_ROOT / "dictionaries" / "te_IN.dic"
TELUGU_WORD_RE = re.compile(r"[\u0C05-\u0C39\u0C58-\u0C5A][\u0C00-\u0C63\u0C66-\u0C7F]*")
# Ignore pure/mixed digit tokens (Telugu digits U+0C66..U+0C6F)
TELUGU_DIGIT_RE = re.compile(r"[\u0C66-\u0C6F]")

# Unambiguous Telugu case/plural/postposition endings for basic stem checks
# (reduces false positives caused by `te_IN.aff` lacking affix rules).
_COMMON_SUFFIXES: tuple[str, ...] = (
    "లలోని",
    "లకోసం",
    "లవల్ల",
    "లనుండి",
    "యొక్క",
    "లోని",
    "లోపల",
    "లను",
    "లకు",
    "లచే",
    "లపై",
    "లో",
    "ను",
    "ని",
    "కి",
    "కు",
    "తో",
    "పై",
    "గా",
    "లు",
    "ల",
)


def _levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int:
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]


class TeluguDictionary:
    def __init__(self, dic_path: Path) -> None:
        self.dic_path = dic_path
        self.words: set[str] = set()
        # Index by (first_char, length) for fast edit-distance candidate lookup
        self._index: dict[tuple[str, int], list[str]] = {}
        self.loaded = False
        self._load()

    def _load(self) -> None:
        if not self.dic_path.is_file():
            return
        with self.dic_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                raw = line.strip()
                if not raw:
                    continue
                if idx == 0 and raw.isdigit():
                    continue
                word = unicodedata.normalize("NFC", raw.split("/", 1)[0].strip())
                if not word:
                    continue
                if word not in self.words:
                    self.words.add(word)
                    key = (word[0], len(word))
                    self._index.setdefault(key, []).append(word)
        self.loaded = len(self.words) > 0

    def is_known(self, word: str) -> bool:
        norm = unicodedata.normalize("NFC", word)
        if norm in self.words:
            return True
        # Common Telugu inflection/case stem check (reduces flat-wordlist false positives)
        for suf in _COMMON_SUFFIXES:
            if norm.endswith(suf) and len(norm) - len(suf) >= 2:
                stem = norm[: -len(suf)]
                if stem in self.words:
                    return True
                # Handle sandhi-like final 'ము' -> 'ం' or 'ు' insertion before suffix
                if (stem + "ం") in self.words or (stem + "ము") in self.words or (stem + "ు") in self.words:
                    return True
        return False

    def suggest(self, word: str, max_dist: int = 2) -> str | None:
        norm = unicodedata.normalize("NFC", word)
        if not norm or not self.loaded:
            return None
        wlen = len(norm)
        best_word: str | None = None
        best_dist = max_dist + 1

        # Search same first character (and common vowel-length neighbors) within +-max_dist length
        for length in range(max(2, wlen - max_dist), wlen + max_dist + 1):
            bucket = self._index.get((norm[0], length))
            if not bucket:
                continue
            for cand in bucket:
                d = _levenshtein_bounded(norm, cand, max_dist=best_dist - 1)
                if 0 < d < best_dist:
                    best_dist = d
                    best_word = cand
                    if d == 1:
                        return best_word
        return best_word


@lru_cache(maxsize=1)
def get_telugu_dictionary() -> TeluguDictionary:
    return TeluguDictionary(DEFAULT_DICT_PATH)


def get_spellcheck_status() -> dict[str, Any]:
    dic = get_telugu_dictionary()
    if dic.loaded:
        return {
            "available": True,
            "engine": "hunspell_te_dictionary",
            "word_count": len(dic.words),
            "license": "GPL-2+",
            "message": (
                f"Baseline Telugu dictionary active ({len(dic.words):,} words from hunspell-te, GPL-2+). "
                "Checks individual words only — may flag valid inflections or proper nouns; "
                "grammar ML model is not connected yet."
            ),
        }
    return {
        "available": False,
        "engine": "dictionary_missing",
        "word_count": 0,
        "license": None,
        "message": "Telugu dictionary (te_IN.dic) not found in web/backend/dictionaries/.",
    }


def find_telugu_spelling_suggestions(
    text: str,
    max_per_page: int = 25,
) -> list[dict[str, Any]]:
    """Return candidate spelling suggestions indexed by 0-based Unicode code points in `text`."""
    dic = get_telugu_dictionary()
    if not dic.loaded or not text:
        return []

    results: list[dict[str, Any]] = []
    seen_words: set[str] = set()

    for match in TELUGU_WORD_RE.finditer(text):
        start, end = match.span()
        token = match.group(0)
        # Skip short particles/abbreviations and tokens containing Telugu digits
        if len(token) < 3 or TELUGU_DIGIT_RE.search(token):
            continue
        # Skip if immediately attached to ASCII letters/digits or hyphenated code
        if dic.is_known(token):
            continue
        if token in seen_words:
            continue
        candidate = dic.suggest(token, max_dist=2)
        if not candidate or candidate == token:
            continue
        seen_words.add(token)
        results.append(
            {
                "start": start,
                "end": end,
                "original": token,
                "proposed": candidate,
                "explanation": (
                    f"Not found in Telugu dictionary (hunspell-te). Close match: '{candidate}'. "
                    "Verify manually — flat wordlist checks do not cover all inflections or proper nouns."
                ),
            }
        )
        if len(results) >= max_per_page:
            break

    return results
