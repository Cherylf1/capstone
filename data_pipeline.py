# -*- coding: utf-8 -*-
"""Shared loading, cleaning and 60/20/20 splitting for every experiment.

Cleaning steps, in order
------------------------
1. Decode with UTF-8, GBK, then UTF-8-SIG (the corpus mixes encodings).
2. Read the ``content`` column; fall back to the first column if headers differ.
3. ``strip()`` and drop empty strings.
4. Drop messages with ``len(text) <= 5``: too short to contain a request,
   a link or a verifiable claim, and a frequent source of label noise.
5. Canonicalise with :func:`text_normalizer.canonicalize` so that training and
   inference see the same surface form.
6. Drop exact duplicates after canonicalisation.
7. Drop texts that carry conflicting labels (same text, two families).
8. Split with a stratified 60/20/20 protocol, ``random_state=42``.

Near-duplicate templates are *not* removed.  That limitation is reported in the
thesis rather than hidden; a grouped or temporal split is future work.
"""
from __future__ import annotations

import csv
import io
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from sklearn.model_selection import train_test_split

from text_normalizer import canonicalize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "data_v2")

NORMAL_FILE = "label00-last.csv"
FRAUD_FILES: Tuple[Tuple[str, str], ...] = (
    ("label01-last.csv", "Impersonating Police"),
    ("label02-last.csv", "Loan Scam"),
    ("label03-last.csv", "Impersonating Customer Service"),
    ("label04-last.csv", "Impersonating Acquaintance"),
)
MIN_LENGTH = 6  # keep len(text) > 5


@dataclass
class StageStats:
    raw: int = 0
    dropped_short: int = 0
    dropped_empty: int = 0
    canonical_changed: int = 0
    dropped_duplicate: int = 0
    dropped_conflict: int = 0
    kept: int = 0
    per_class: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "raw": self.raw,
            "dropped_empty": self.dropped_empty,
            "dropped_short": self.dropped_short,
            "canonical_changed": self.canonical_changed,
            "dropped_duplicate": self.dropped_duplicate,
            "dropped_conflict": self.dropped_conflict,
            "kept": self.kept,
            "per_class": self.per_class,
        }


def _decode(path: str) -> str:
    data = open(path, "rb").read()
    last_error: Exception | None = None
    for encoding in ("utf-8", "gbk", "utf-8-sig"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError as exc:  # pragma: no cover - data dependent
            last_error = exc
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"cannot decode {path}: {last_error}")


def read_rows(path: str) -> List[str]:
    """Return the raw ``content`` values of one CSV, header skipped."""
    text = _decode(path)
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = reader.fieldnames or []
    if fieldnames and "content" in fieldnames:
        return [(row.get("content") or "").strip() for row in reader]
    # Fallback: first column, header skipped.
    rows = list(csv.reader(io.StringIO(text)))
    return [row[0].strip() for row in rows[1:] if row]


def _clean_records(
    pairs: Sequence[Tuple[str, str]],
    stats: StageStats,
) -> List[Tuple[str, str]]:
    """Apply steps 3-7 and update *stats* in place."""
    seen: Dict[str, str] = {}
    conflicts = set()
    for raw_text, label in pairs:
        stats.raw += 1
        if not raw_text:
            stats.dropped_empty += 1
            continue
        text = raw_text.strip()
        if len(text) <= 5:
            stats.dropped_short += 1
            continue
        canonical = canonicalize(text)
        if canonical != text:
            stats.canonical_changed += 1
        if len(canonical) <= 5:
            stats.dropped_short += 1
            continue
        if canonical in seen:
            if seen[canonical] != label:
                conflicts.add(canonical)
            else:
                stats.dropped_duplicate += 1
            continue
        seen[canonical] = label
    for text in conflicts:
        seen.pop(text, None)
    stats.dropped_conflict = len(conflicts)
    kept = [(text, label) for text, label in seen.items()]
    stats.kept = len(kept)
    for _, label in kept:
        stats.per_class[label] = stats.per_class.get(label, 0) + 1
    return kept


def load_binary() -> Tuple[List[str], List[int], StageStats]:
    """Normal = 0, any fraud family = 1."""
    pairs: List[Tuple[str, str]] = []
    normal_path = os.path.join(SAMPLE_DIR, NORMAL_FILE)
    if os.path.exists(normal_path):
        pairs.extend((text, "0") for text in read_rows(normal_path))
    for filename, _ in FRAUD_FILES:
        path = os.path.join(SAMPLE_DIR, filename)
        if os.path.exists(path):
            pairs.extend((text, "1") for text in read_rows(path))
    stats = StageStats()
    kept = _clean_records(pairs, stats)
    texts = [text for text, _ in kept]
    labels = [int(label) for _, label in kept]
    return texts, labels, stats


def load_four_class() -> Tuple[List[str], List[str], StageStats]:
    """Four fraud families; normal messages are excluded by design."""
    pairs: List[Tuple[str, str]] = []
    for filename, family in FRAUD_FILES:
        path = os.path.join(SAMPLE_DIR, filename)
        if os.path.exists(path):
            pairs.extend((text, family) for text in read_rows(path))
    stats = StageStats()
    kept = _clean_records(pairs, stats)
    texts = [text for text, _ in kept]
    labels = [label for _, label in kept]
    return texts, labels, stats


def split_60_20_20(
    texts: Sequence[str],
    labels: Sequence,
    seed: int = 42,
) -> Dict[str, Tuple[List[str], List]]:
    """Stratified 60/20/20 split; the test partition is returned untouched."""
    x_train, x_rest, y_train, y_rest = train_test_split(
        list(texts), list(labels), test_size=0.4, random_state=seed, stratify=list(labels)
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=seed, stratify=y_rest
    )
    return {
        "train": (x_train, y_train),
        "val": (x_val, y_val),
        "test": (x_test, y_test),
    }


def _count(labels: Sequence) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for label in labels:
        key = str(label)
        out[key] = out.get(key, 0) + 1
    return out


def build_all() -> dict:
    """Load both corpora, split them, and return a serialisable summary."""
    binary_texts, binary_labels, binary_stats = load_binary()
    binary_splits = split_60_20_20(binary_texts, binary_labels)

    four_texts, four_labels, four_stats = load_four_class()
    four_splits = split_60_20_20(four_texts, four_labels)

    summary = {
        "cleaning": {
            "min_length": MIN_LENGTH,
            "canonicalize": True,
            "steps": [
                "decode utf-8/gbk/utf-8-sig",
                "strip",
                "drop empty",
                "drop len<=5",
                "nfkc + strip format/emoji + confusable fold + opencc t2s + split-keyword repair + whitespace collapse",
                "drop exact duplicates after canonicalisation",
                "drop cross-label conflicts",
            ],
        },
        "binary": {
            "stats": binary_stats.as_dict(),
            "splits": {name: _count(y) for name, (_, y) in binary_splits.items()},
        },
        "four_class": {
            "stats": four_stats.as_dict(),
            "splits": {name: _count(y) for name, (_, y) in four_splits.items()},
        },
    }
    return {
        "summary": summary,
        "binary": {
            "splits": binary_splits,
            "stats": binary_stats,
        },
        "four_class": {
            "splits": four_splits,
            "stats": four_stats,
        },
    }


def save_summary(summary: dict, directory: str = REPORT_DIR) -> str:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "data_cleaning.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return path


if __name__ == "__main__":
    bundle = build_all()
    path = save_summary(bundle["summary"])
    print(json.dumps(bundle["summary"], ensure_ascii=False, indent=2))
    print("written:", path)