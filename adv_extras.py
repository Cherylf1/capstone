# -*- coding: utf-8 -*-
"""Supplementary adversarial metrics: keyword recovery and raw-vs-canonical typing.

The main sweep (adversarial_harness.py --mode sweep) scores the rule engine and
the binary BERT model on the raw and the canonical string.  The typing model is
LR-based and fast, but the sweep only runs it on the canonical string.  This
script fills the two remaining cells that the thesis needs:

* keyword-occurrence recovery, raw and after canonicalisation, per family and
  strength;
* four-class typing accuracy on the raw attacked string versus the canonical
  string.

It re-generates exactly the same variants as the sweep (same seed sequence), so
the numbers line up row for row with ``reports/adv_v2/sweep.csv``.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import pandas as pd

import fraud_detector
import fraud_type_classifier
from adversarial_harness import FAMILIES, SEED, STRENGTH_NAME, load_eval_sets
from data_pipeline import build_all
from text_normalizer import canonicalize

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports", "adv_v2")

KEYWORDS = sorted(
    {
        kw
        for values in fraud_detector.RULE_KEYWORDS.values()
        for kw in values
        if len(kw) >= 2
    },
    key=len,
    reverse=True,
)


def count_keywords(text: str) -> int:
    return sum(text.count(kw) for kw in KEYWORDS)


def recovered(original: str, attacked: str) -> float:
    """Share of the original keyword occurrences still present in *attacked*."""
    total = 0
    kept = 0
    for kw in KEYWORDS:
        n = original.count(kw)
        if not n:
            continue
        total += n
        kept += min(n, attacked.count(kw))
    return 1.0 if total == 0 else kept / total


def mean(xs) -> float:
    return round(float(np.mean(xs)), 4) if len(xs) else 0.0


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    fraud, labels, normal = load_eval_sets()

    # Only part of the adversarial sample belongs to the typing model's own
    # test split; the rest is in its training or validation partition.  Typing
    # accuracy is therefore reported twice: on the whole sample and on the
    # subset that the typing model has never seen.
    typing_test = set(build_all()["four_class"]["splits"]["test"][0])
    in_test = [i for i, text in enumerate(fraud) if text in typing_test]
    print(f"typing-model test overlap: {len(in_test)}/{len(fraud)}")
    rows = []

    def score(original, attacked, label=None):
        canon = canonicalize(attacked)
        rec_raw = recovered(original, attacked)
        rec_norm = recovered(original, canon)
        type_raw = fraud_type_classifier.classify_type(attacked) or {}
        type_norm = fraud_type_classifier.classify_type(canon) or {}
        return {
            "kw_rec_raw": rec_raw,
            "kw_rec_norm": rec_norm,
            "type_raw": type_raw.get("fraud_type", ""),
            "type_norm": type_norm.get("fraud_type", ""),
        }

    def typing(scored, key):
        full = mean([s[key] == lab for s, lab in zip(scored, labels)])
        subset = mean([scored[i][key] == labels[i] for i in in_test])
        return full, subset

    clean = [score(t, t) for t in fraud]
    tr_full, tr_sub = typing(clean, "type_raw")
    tn_full, tn_sub = typing(clean, "type_norm")
    rows.append({
        "family": "None", "strength": "clean",
        "kw_rec_raw": mean([s["kw_rec_raw"] for s in clean]),
        "kw_rec_norm": mean([s["kw_rec_norm"] for s in clean]),
        "type_acc_raw": tr_full, "type_acc_norm": tn_full,
        "type_acc_raw_test": tr_sub, "type_acc_norm_test": tn_sub,
    })

    for family, fn, max_level in FAMILIES:
        for level in range(1, max_level + 1):
            variants = [fn(t, level, random.Random(SEED + i)) for i, t in enumerate(fraud)]
            scored = [score(t, v) for t, v in zip(fraud, variants)]
            tr_full, tr_sub = typing(scored, "type_raw")
            tn_full, tn_sub = typing(scored, "type_norm")
            row = {
                "family": family, "strength": STRENGTH_NAME[level],
                "kw_rec_raw": mean([s["kw_rec_raw"] for s in scored]),
                "kw_rec_norm": mean([s["kw_rec_norm"] for s in scored]),
                "type_acc_raw": tr_full, "type_acc_norm": tn_full,
                "type_acc_raw_test": tr_sub, "type_acc_norm_test": tn_sub,
            }
            rows.append(row)
            print(f"  {family:<12} {STRENGTH_NAME[level]:<7} "
                  f"kw raw={row['kw_rec_raw']:.3f} norm={row['kw_rec_norm']:.3f} "
                  f"type raw={row['type_acc_raw']:.3f} norm={row['type_acc_norm']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "sweep_extras.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "n_fraud": len(fraud),
        "n_typing_test": len(in_test),
        "n_keywords": len(KEYWORDS),
        "worst_raw": df.sort_values("kw_rec_raw").head(5)[
            ["family", "strength", "kw_rec_raw", "kw_rec_norm"]
        ].to_dict("records"),
        "type_raw_min": float(df["type_acc_raw"].min()),
        "type_norm_min": float(df["type_acc_norm"].min()),
    }
    with open(os.path.join(OUT_DIR, "sweep_extras.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()