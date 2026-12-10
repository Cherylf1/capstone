# -*- coding: utf-8 -*-
"""End-to-end cascade evaluation with the language model in the loop.

Sixty messages are pushed through the production entry point
(``fraud_detector.detect_fraud``): twenty clean fraudulent messages, twenty
against the strongest mixed perturbation, ten clean normal messages and ten
perturbed normal messages.  The script records the deciding layer, the final
verdict, the assigned fraud type, and wall-clock latency.

Requires Ollama with ``qwen2.5:7b`` for the escalation layer; if the service is
unavailable the run still completes but every escalated message is decided by
the offline rule fallback, and the summary records ``llm_available: false``.
"""
from __future__ import annotations

import json
import os
import random
import statistics
import time

import pandas as pd

import fraud_detector
import ml_classifier
from adversarial_harness import load_eval_sets, p_blend
from text_normalizer import canonicalize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "reports", "adv_v2")
SEED = 20261123


def build_messages():
    fraud, labels, normal = load_eval_sets()
    rng = random.Random(SEED)
    clean_fraud = rng.sample(fraud, 20)
    adv_fraud = [p_blend(t, 3, random.Random(SEED + i)) for i, t in enumerate(clean_fraud)]
    clean_normal = rng.sample(normal, 10)
    adv_normal = [p_blend(t, 3, random.Random(SEED + 500 + i)) for i, t in enumerate(clean_normal)]

    family = {}
    from data_pipeline import FRAUD_FILES, read_rows
    for filename, name in FRAUD_FILES:
        path = os.path.join(BASE_DIR, "sample", filename)
        if os.path.exists(path):
            for raw in read_rows(path):
                if raw:
                    family.setdefault(canonicalize(raw), name)

    items = []
    for text in clean_fraud:
        items.append({"group": "fraud-clean", "text": text, "expect_fraud": True,
                      "family": family.get(text, "")})
    for text, orig in zip(adv_fraud, clean_fraud):
        items.append({"group": "fraud-blend", "text": text, "expect_fraud": True,
                      "family": family.get(orig, "")})
    for text in clean_normal:
        items.append({"group": "normal-clean", "text": text, "expect_fraud": False, "family": ""})
    for text in adv_normal:
        items.append({"group": "normal-blend", "text": text, "expect_fraud": False, "family": ""})
    return items


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    llm_available = fraud_detector.check_ollama_available()
    print(f"llm_available: {llm_available}")
    items = build_messages()
    print(f"messages: {len(items)}")

    rows = []
    for i, item in enumerate(items, 1):
        t0 = time.perf_counter()
        result = fraud_detector.detect_fraud(item["text"])
        latency = (time.perf_counter() - t0) * 1000
        data = result.to_dict()
        rows.append({
            "group": item["group"],
            "expect_fraud": item["expect_fraud"],
            "predicted_fraud": result.is_fraud,
            "correct": result.is_fraud == item["expect_fraud"],
            "detect_layer": data.get("detect_layer", ""),
            "type_layer": data.get("type_layer", ""),
            "fraud_type": data.get("fraud_type", ""),
            "family": item["family"],
            "type_correct": (data.get("fraud_type") == item["family"]) if item["family"] else None,
            "risk_level": data.get("risk_level", ""),
            "risk_score": data.get("risk_score", 0),
            "confidence": data.get("confidence", 0),
            "normalized_changed": data.get("normalized_text", "") != item["text"],
            "latency_ms": round(latency, 1),
        })
        print(f"  {i:02d}/{len(items)} {item['group']:<13} "
              f"{'FRAUD' if result.is_fraud else 'pass ':<6} "
              f"{data.get('detect_layer',''):<26} {latency:7.1f} ms")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "cascade.csv"), index=False, encoding="utf-8-sig")

    def group_summary(name: str) -> dict:
        sub = df[df["group"] == name]
        if sub.empty:
            return {}
        return {
            "n": int(len(sub)),
            "accuracy": round(float(sub["correct"].mean()), 4),
            "mean_latency_ms": round(float(sub["latency_ms"].mean()), 1),
            "median_latency_ms": round(float(sub["latency_ms"].median()), 1),
            "p95_latency_ms": round(float(sub["latency_ms"].quantile(0.95)), 1),
        }

    fraud_rows = df[df["expect_fraud"]]
    normal_rows = df[~df["expect_fraud"]]
    type_rows = fraud_rows[fraud_rows["type_correct"].notna()]

    summary = {
        "llm_available": llm_available,
        "binary_backend": ml_classifier.backend(),
        "thresholds": {"high": ml_classifier.HIGH_FRAUD, "low": ml_classifier.LOW_FRAUD},
        "overall": {
            "n": int(len(df)),
            "accuracy": round(float(df["correct"].mean()), 4),
            "detection_rate": round(float(fraud_rows["predicted_fraud"].mean()), 4),
            "false_positive_rate": round(float(normal_rows["predicted_fraud"].mean()), 4),
        },
        "groups": {g: group_summary(g) for g in sorted(df["group"].unique())},
        "layers": df["detect_layer"].value_counts().to_dict(),
        "type_accuracy": round(float(type_rows["type_correct"].mean()), 4) if len(type_rows) else None,
        "type_n": int(len(type_rows)),
        "latency": {
            "median": round(float(df["latency_ms"].median()), 1),
            "p95": round(float(df["latency_ms"].quantile(0.95)), 1),
            "mean": round(float(df["latency_ms"].mean()), 1),
            "max": round(float(df["latency_ms"].max()), 1),
        },
        "canonicalisation_changed": int(df["normalized_changed"].sum()),
    }
    with open(os.path.join(OUT_DIR, "cascade_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("written:", os.path.join(OUT_DIR, "cascade_summary.json"))


if __name__ == "__main__":
    main()