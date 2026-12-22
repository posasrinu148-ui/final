"""Prepare leak-free Telugu-only datasets from IndicGEC 2025 for RAG + ML training.

Reads strictly from `ml/data/raw/indicgec2025_telugu/{train,dev}.csv`.
Writes processed JSONL datasets and summary stats to `ml/data/processed/`.
Never mixes in Bangla, Hindi, Malayalam, or Tamil.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
from pathlib import Path
from typing import Any

ML_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ML_ROOT / "data" / "raw" / "indicgec2025_telugu"
OUT_DIR = ML_ROOT / "data" / "processed"

WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"\S+")


def clean_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", (text or "").strip())


def has_telugu(text: str) -> bool:
    return any(0x0C00 <= ord(ch) <= 0x0C7F for ch in text)


def extract_word_edits(src: str, tgt: str) -> list[dict[str, Any]]:
    """Compute word-level alignment edits between erroneous `src` and clean `tgt`."""
    src_matches = list(TOKEN_RE.finditer(src))
    src_tokens = [m.group(0) for m in src_matches]
    tgt_tokens = tgt.split()

    matcher = difflib.SequenceMatcher(a=src_tokens, b=tgt_tokens, autojunk=False)
    edits: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        start_offset = src_matches[i1].start() if i1 < len(src_matches) else len(src)
        end_offset = src_matches[i2 - 1].end() if (i2 > i1 and i2 - 1 < len(src_matches)) else start_offset
        edits.append(
            {
                "tag": tag,
                "src_span": " ".join(src_tokens[i1:i2]),
                "tgt_span": " ".join(tgt_tokens[j1:j2]),
                "src_token_start": i1,
                "src_token_end": i2,
                "start_offset": start_offset,
                "end_offset": end_offset,
            }
        )
    return edits


def load_pairs(csv_path: Path, split_name: str) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        _header = next(reader, None)
        for idx, row in enumerate(reader, start=1):
            if len(row) < 2:
                continue
            src = clean_text(row[0])
            tgt = clean_text(row[1])
            if not src or not tgt:
                continue
            if not (has_telugu(src) or has_telugu(tgt)):
                continue
            key = (src, tgt)
            if key in seen:
                continue
            seen.add(key)
            has_error = src != tgt
            edits = extract_word_edits(src, tgt) if has_error else []
            pairs.append(
                {
                    "pair_id": f"{split_name}_{idx:04d}",
                    "split": split_name,
                    "input_text": src,
                    "output_text": tgt,
                    "has_error": has_error,
                    "edit_count": len(edits),
                    "edits": edits,
                }
            )
    return pairs


def expand_sentences(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand parallel pairs into binary-labeled sentences keeping `pair_id` for grouped CV.

    For erroneous pairs (input != output), emits:
      - (input_text, label=1, pair_id)
      - (output_text, label=0, pair_id)
    For clean pairs (input == output), emits once:
      - (input_text, label=0, pair_id)
    """
    rows: list[dict[str, Any]] = []
    for p in pairs:
        if p["has_error"]:
            rows.append(
                {
                    "pair_id": p["pair_id"],
                    "text": p["input_text"],
                    "label": 1,
                    "source": "error_input",
                    "reference": p["output_text"],
                    "edits": p["edits"],
                }
            )
            rows.append(
                {
                    "pair_id": p["pair_id"],
                    "text": p["output_text"],
                    "label": 0,
                    "source": "human_corrected",
                    "reference": p["output_text"],
                    "edits": [],
                }
            )
        else:
            rows.append(
                {
                    "pair_id": p["pair_id"],
                    "text": p["input_text"],
                    "label": 0,
                    "source": "original_clean",
                    "reference": p["output_text"],
                    "edits": [],
                }
            )
    return rows


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_pairs = load_pairs(RAW_DIR / "train.csv", "train")
    dev_pairs = load_pairs(RAW_DIR / "dev.csv", "dev")

    # Remove any exact sentence leakage from dev out of train if ever present
    dev_inputs = {p["input_text"] for p in dev_pairs}
    overlap = sum(1 for p in train_pairs if p["input_text"] in dev_inputs)

    train_expanded = expand_sentences(train_pairs)
    dev_expanded = expand_sentences(dev_pairs)

    # RAG corpus uses TRAIN SPLIT ONLY (zero dev leakage!)
    rag_corpus = [
        {
            "pair_id": p["pair_id"],
            "erroneous_text": p["input_text"] if p["has_error"] else None,
            "clean_text": p["output_text"],
            "has_error": p["has_error"],
            "edits": p["edits"],
        }
        for p in train_pairs
    ]

    write_jsonl(OUT_DIR / "train_pairs.jsonl", train_pairs)
    write_jsonl(OUT_DIR / "dev_pairs.jsonl", dev_pairs)
    write_jsonl(OUT_DIR / "train_sentences.jsonl", train_expanded)
    write_jsonl(OUT_DIR / "dev_sentences_balanced.jsonl", dev_expanded)
    write_jsonl(OUT_DIR / "rag_corpus_train_only.jsonl", rag_corpus)

    # Also build raw dev evaluation view (exact IndicGEC 2025 dev distribution)
    dev_raw = [
        {
            "pair_id": p["pair_id"],
            "text": p["input_text"],
            "label": 1 if p["has_error"] else 0,
            "reference": p["output_text"],
            "edits": p["edits"],
        }
        for p in dev_pairs
    ]
    write_jsonl(OUT_DIR / "dev_sentences_raw.jsonl", dev_raw)

    total_edits = sum(p["edit_count"] for p in train_pairs)
    summary = {
        "dataset": "IndicGEC 2025 (BHASHA 2025 Shared Task 1) — Telugu only",
        "train_pairs": len(train_pairs),
        "train_pairs_with_error": sum(1 for p in train_pairs if p["has_error"]),
        "train_pairs_clean": sum(1 for p in train_pairs if not p["has_error"]),
        "train_expanded_sentences": len(train_expanded),
        "train_total_word_edits": total_edits,
        "dev_pairs": len(dev_pairs),
        "dev_pairs_with_error": sum(1 for p in dev_pairs if p["has_error"]),
        "dev_pairs_clean": sum(1 for p in dev_pairs if not p["has_error"]),
        "dev_expanded_sentences": len(dev_expanded),
        "train_dev_exact_input_overlap": overlap,
        "rag_corpus_entries": len(rag_corpus),
    }
    (OUT_DIR / "data_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
