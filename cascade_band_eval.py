# -*- coding: utf-8 -*-
"""Exercise the third (language-model) layer on messages that actually reach it.

The multi-strength sweep and the 60-message cascade sample never escalated: the
binary classifier was either confident enough to decide or the canonicaliser
restored the original signal.  The white-box adaptive attack, however, produces
messages whose probability falls inside the [0.05, 0.95] band.

This script takes the rate=0.20 band-evading messages from
``reports/adv_v2/adaptive.csv`` and pushes them through the production entry
point with the local language model available, recording the deciding layer,
the verdict, the assigned type and the latency.  It therefore measures the one
path the other experiments leave unmeasured.
"""
from __future__ import annotations

import json
import os
import random
import time

import pandas as pd

import fraud_detector
import ml_classifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "reports", "adv_v2")
SEED = 20261123
N_SAMPLE = 15


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT_DIR, "adaptive.csv"), encoding="utf-8-sig")
    band = df[(df["attacked_prob"] >= 0.05) & (df["attacked_prob"] < 0.95)]
    print(f"messages inside the escalation band (all budgets): {len(band)}")
    print(band.groupby("rate").size().to_dict())
    picks = band.sort_values(["rate", "index"])

    llm_available = fraud_detector.check_ollama_available()
    print(f"llm_available: {llm_available}")

    rows = []
    for i, rec in enumerate(picks.itertuples(), 1):
        text = rec.attacked
        t0 = time.perf_counter()
        result = fraud_detector.detect_fraud(text)
        latency = (time.perf_counter() - t0) * 1000
        data = result.to_dict()
        rows.append({
            "index": int(rec.index),
            "bert_prob_before": float(rec.attacked_prob),
            "predicted_fraud": result.is_fraud,
            "correct": bool(result.is_fraud),
            "detect_layer": data.get("detect_layer", ""),
            "fraud_type": data.get("fraud_type", ""),
            "risk_level": data.get("risk_level", ""),
            "confidence": data.get("confidence", 0),
            "latency_ms": round(latency, 1),
        })
        print(f"  {i:02d}/{len(picks)} {'FRAUD' if result.is_fraud else 'pass ':<6} "
              f"{data.get('detect_layer',''):<16} {data.get('fraud_type',''):<12} {latency:7.1f} ms")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "cascade_band.csv"), index=False, encoding="utf-8-sig")
    escalated = out[out["detect_layer"] != "ml_classifier"]
    summary = {
        "llm_available": llm_available,
        "n": int(len(out)),
        "n_escalated": int(len(escalated)),
        "accuracy": round(float(out["correct"].mean()), 4),
        "accuracy_escalated": round(float(escalated["correct"].mean()), 4) if len(escalated) else None,
        "layers": out["detect_layer"].value_counts().to_dict(),
        "latency_all": {
            "median": round(float(out["latency_ms"].median()), 1),
            "mean": round(float(out["latency_ms"].mean()), 1),
            "p95": round(float(out["latency_ms"].quantile(0.95)), 1),
            "max": round(float(out["latency_ms"].max()), 1),
        },
        "latency_escalated": {
            "median": round(float(escalated["latency_ms"].median()), 1),
            "max": round(float(escalated["latency_ms"].max()), 1),
        } if len(escalated) else {},
        "binary_backend": ml_classifier.backend(),
        "thresholds": {"high": ml_classifier.HIGH_FRAUD, "low": ml_classifier.LOW_FRAUD},
    }
    with open(os.path.join(OUT_DIR, "cascade_band.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()