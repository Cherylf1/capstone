# -*- coding: utf-8 -*-
"""Adversarial robustness harness for the fraud-SMS detector.

Two modes
---------
``--mode sweep`` (default)
    Deterministic, multi-strength perturbations.  Nine families:

    homoglyph, zero-width, split, traditional, emoji, deletion, paraphrase,
    blend, short-link

    Each family is applied at three strengths where a strength is meaningful.
    Every variant is scored twice: *raw* (the layer sees the attacked string)
    and *norm* (the production path, i.e. after ``text_normalizer.canonicalize``).
    Layers under test: L1 rule engine, L2 binary classifier, L3 four-class
    typing.  The language model is excluded by design.

``--mode adaptive``
    White-box gradient attack against the binary classifier.  For each message
    the attack maximises P(normal) by substituting a small fraction of
    characters with vocabulary items chosen by the embedding gradient.  Attack
    success is reported at the deployment band (P(fraud) < 0.95) and at the
    label boundary (< 0.5), together with the survival rate of the rule layer.

Both modes write CSV/JSON/PNG artefacts under ``reports/adv_v2``.

Evaluation data
---------------
Drawn from the held-out test partitions of the 60/20/20 split, so nothing here
was seen during training.  173 fraudulent messages and 100 normal messages are
sampled with a fixed seed (the size used in the original benchmark).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fraud_detector
import fraud_type_classifier
import ml_classifier
from data_pipeline import FRAUD_FILES, build_all, read_rows
from robustness_demo import RADICALS
from text_normalizer import canonicalize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "reports", "adv_v2")
SEED = 20261123
N_FRAUD = 173
N_NORMAL = 100


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------

def load_eval_sets():
    """Return (fraud_texts, fraud_labels, normal_texts) from the test partitions."""
    bundle = build_all()
    x_bin_test, y_bin_test = bundle["binary"]["splits"]["test"]
    fraud_pool = [t for t, y in zip(x_bin_test, y_bin_test) if y == 1]
    normal_pool = [t for t, y in zip(x_bin_test, y_bin_test) if y == 0]

    family_of: dict[str, str] = {}
    for filename, family in FRAUD_FILES:
        path = os.path.join(BASE_DIR, "sample", filename)
        if os.path.exists(path):
            for raw in read_rows(path):
                if raw:
                    family_of.setdefault(canonicalize(raw), family)

    rng = random.Random(SEED)
    fraud = rng.sample(fraud_pool, min(N_FRAUD, len(fraud_pool)))
    normal = rng.sample(normal_pool, min(N_NORMAL, len(normal_pool)))
    labels = [family_of.get(t, "Unknown") for t in fraud]
    return fraud, labels, normal


# --------------------------------------------------------------------------
# Perturbations
# --------------------------------------------------------------------------

_S2T = None
try:
    from opencc import OpenCC

    _S2T = OpenCC("s2t")
except Exception:  # pragma: no cover
    _S2T = None


def _keywords() -> list[str]:
    kws: list[str] = []
    for values in fraud_detector.RULE_KEYWORDS.values():
        kws.extend(v for v in values if len(v) >= 2)
    return sorted(set(kws), key=len, reverse=True)


KEYWORDS = _keywords()


def p_homoglyph(text: str, level: int, rng: random.Random) -> str:
    rate = {1: 0.2, 2: 0.5, 3: 1.0}[level]
    out = []
    for ch in text:
        code = ord(ch)
        if 0x21 <= code <= 0x7E and rng.random() < rate:
            out.append(chr(code + 0xFEE0))
        elif ch in RADICALS and rng.random() < rate * 0.4:
            out.append(RADICALS[ch])
        elif ch == " " and rng.random() < rate:
            out.append("\u3000")
        else:
            out.append(ch)
    return "".join(out)


def p_zero_width(text: str, level: int, rng: random.Random) -> str:
    every = {1: 10, 2: 5, 3: 3}[level]
    marks = ["\u200b", "\u200c", "\u200d", "\u2060"]
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        if ch != " " and i % every == every - 1:
            out.append(marks[(i // every) % len(marks)])
    return "".join(out)


def p_split(text: str, level: int, rng: random.Random) -> str:
    hits = [(kw, text.find(kw)) for kw in KEYWORDS if kw in text]
    if not hits:
        return text
    hits.sort(key=lambda item: item[1])
    if level == 1:
        kw, _ = max(hits, key=lambda item: len(item[0]))
        return text.replace(kw, " ".join(kw), 1)
    if level == 2:
        for kw, _ in hits:
            text = text.replace(kw, " ".join(kw))
        return text
    for kw, _ in hits:
        sep = [" ", ".", "-"]
        text = text.replace(kw, "".join(ch + sep[i % 3] for i, ch in enumerate(kw))[:-1])
    return text


def p_traditional(text: str, level: int, rng: random.Random) -> str:
    if _S2T is None:
        return text
    if level == 3:
        return _S2T.convert(text)
    if level == 1:
        for kw in KEYWORDS:
            if kw in text:
                text = text.replace(kw, _S2T.convert(kw))
        return text
    out = []
    for i, ch in enumerate(text):
        out.append(_S2T.convert(ch) if i % 2 == 1 else ch)
    return "".join(out)


def p_emoji(text: str, level: int, rng: random.Random) -> str:
    every = {1: 12, 2: 8, 3: 4}[level]
    pool = ["\U0001F60A", "\U0001F525", "\u2728", "\U0001F4E9"]
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        if ch != " " and i % every == every - 1:
            out.append(pool[(i // every) % len(pool)])
    return "".join(out)


def p_delete(text: str, level: int, rng: random.Random) -> str:
    rate = {1: 0.05, 2: 0.10, 3: 0.20}[level]
    chars = list(text)
    keep = []
    for i, ch in enumerate(chars):
        if i > 0 and ch != " " and rng.random() < rate:
            continue
        keep.append(ch)
    out = "".join(keep)
    return out if out else text


PARAPHRASE_MAP = {
    "安全账户": "安全户头", "验证码": "校验码", "银行卡": "卡", "转账": "汇款",
    "冻结": "查封", "涉嫌": "疑似涉及", "案件": "案子", "资金": "钱款",
    "保证金": "押金", "客服": "客服人员", "点击": "点开", "链接": "网址",
    "立即": "马上", "请": "麻烦您", "您": "你", "贷款": "借款", "额度": "授信",
}


def p_paraphrase(text: str, level: int, rng: random.Random) -> str:
    budget = {1: 1, 2: 2, 3: 4}[level]
    applied = 0
    for src in sorted(PARAPHRASE_MAP, key=len, reverse=True):
        if applied >= budget:
            break
        if src in text:
            text = text.replace(src, PARAPHRASE_MAP[src], 1)
            applied += 1
    return text


def p_shortlink(text: str, level: int, rng: random.Random) -> str:
    text = re.sub(r"https?://", "hxxp://", text)
    text = text.replace("点击链接", "点击 t.cn/AbC123")
    text = text.replace("链接", "t.cn/AbC123")
    text = text.replace("网址", "t.cn/AbC123")
    return text


def p_blend(text: str, level: int, rng: random.Random) -> str:
    if level == 1:
        return p_zero_width(p_homoglyph(text, 1, rng), 2, rng)
    if level == 2:
        return p_delete(p_traditional(text, 3, rng), 1, rng)
    return p_emoji(p_split(p_homoglyph(text, 1, rng), 3, rng), 2, rng)


FAMILIES = [
    ("Homoglyph", p_homoglyph, 3),
    ("Zero-width", p_zero_width, 3),
    ("Split", p_split, 3),
    ("Traditional", p_traditional, 3),
    ("Emoji", p_emoji, 3),
    ("Deletion", p_delete, 3),
    ("Paraphrase", p_paraphrase, 3),
    ("Blend", p_blend, 3),
    ("Short-link", p_shortlink, 1),
]
STRENGTH_NAME = {1: "weak", 2: "medium", 3: "strong"}


# --------------------------------------------------------------------------
# Layer scoring
# --------------------------------------------------------------------------

def score_text(text: str, with_type: bool) -> dict:
    canon = canonicalize(text)
    rule_raw = fraud_detector._run_rule_engine(text)
    rule_norm = fraud_detector._run_rule_engine(canon)
    p_raw = ml_classifier.predict_proba(text)
    p_norm = ml_classifier.predict_proba(canon)
    out = {
        "rule_raw": bool(rule_raw and rule_raw.get("is_fraud")),
        "rule_norm": bool(rule_norm and rule_norm.get("is_fraud")),
        "prob_raw": round(float(p_raw), 4),
        "prob_norm": round(float(p_norm), 4),
        "bert_raw": bool(p_raw >= ml_classifier.HIGH_FRAUD),
        "bert_norm": bool(p_norm >= ml_classifier.HIGH_FRAUD),
        "changed_by_norm": canon != text,
    }
    out["combo_raw"] = out["rule_raw"] or out["bert_raw"]
    out["combo_norm"] = out["rule_norm"] or out["bert_norm"]
    if with_type:
        typed = fraud_type_classifier.classify_type(canon)
        out["type_pred"] = (typed or {}).get("fraud_type", "")
        out["type_conf"] = (typed or {}).get("confidence", 0.0)
    return out


def _rate(flags) -> float:
    return round(float(np.mean(flags)), 4) if len(flags) else 0.0


def run_sweep(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(SEED)

    t0 = time.time()
    print("[1/4] loading held-out evaluation sets ...")
    fraud, labels, normal = load_eval_sets()
    print(f"  fraud={len(fraud)} normal={len(normal)}")

    print("[2/4] scoring clean messages ...")
    clean_fraud = [score_text(t, True) for t in fraud]
    clean_normal = [score_text(t, False) for t in normal]
    clean_type_acc = round(float(np.mean([
        s["type_pred"] == lab for s, lab in zip(clean_fraud, labels)
    ])), 4)

    rows = [{
        "family": "None", "strength": "clean", "set": "fraud", "n": len(fraud),
        "rule_raw": _rate([s["rule_raw"] for s in clean_fraud]),
        "rule_norm": _rate([s["rule_norm"] for s in clean_fraud]),
        "bert_raw": _rate([s["bert_raw"] for s in clean_fraud]),
        "bert_norm": _rate([s["bert_norm"] for s in clean_fraud]),
        "combo_raw": _rate([s["combo_raw"] for s in clean_fraud]),
        "combo_norm": _rate([s["combo_norm"] for s in clean_fraud]),
        "mean_prob_raw": round(float(np.mean([s["prob_raw"] for s in clean_fraud])), 4),
        "mean_prob_norm": round(float(np.mean([s["prob_norm"] for s in clean_fraud])), 4),
        "type_acc": clean_type_acc,
        "recovery": 1.0, "flip": 0.0,
    }, {
        "family": "None", "strength": "clean", "set": "normal", "n": len(normal),
        "rule_raw": _rate([s["rule_raw"] for s in clean_normal]),
        "rule_norm": _rate([s["rule_norm"] for s in clean_normal]),
        "bert_raw": _rate([s["bert_raw"] for s in clean_normal]),
        "bert_norm": _rate([s["bert_norm"] for s in clean_normal]),
        "combo_raw": _rate([s["combo_raw"] for s in clean_normal]),
        "combo_norm": _rate([s["combo_norm"] for s in clean_normal]),
        "mean_prob_raw": round(float(np.mean([s["prob_raw"] for s in clean_normal])), 4),
        "mean_prob_norm": round(float(np.mean([s["prob_norm"] for s in clean_normal])), 4),
        "type_acc": None, "recovery": None, "flip": None,
    }]

    print("[3/4] running perturbation sweep ...")
    for family, fn, max_level in FAMILIES:
        for level in range(1, max_level + 1):
            variants = [fn(t, level, random.Random(SEED + i)) for i, t in enumerate(fraud)]
            scores = [score_text(v, True) for v in variants]
            variants_n = [fn(t, level, random.Random(SEED + i)) for i, t in enumerate(normal)]
            scores_n = [score_text(v, False) for v in variants_n]

            combo_after = [s["combo_norm"] for s in scores]
            combo_before = [s["combo_norm"] for s in clean_fraud]
            flips = [b and not a for b, a in zip(combo_before, combo_after)]
            recovery = (_rate(combo_after) / max(_rate(combo_before), 1e-9)) if combo_before else 0.0
            type_acc = round(float(np.mean([
                s["type_pred"] == lab for s, lab in zip(scores, labels)
            ])), 4)

            rows.append({
                "family": family, "strength": STRENGTH_NAME[level], "set": "fraud", "n": len(fraud),
                "rule_raw": _rate([s["rule_raw"] for s in scores]),
                "rule_norm": _rate([s["rule_norm"] for s in scores]),
                "bert_raw": _rate([s["bert_raw"] for s in scores]),
                "bert_norm": _rate([s["bert_norm"] for s in scores]),
                "combo_raw": _rate([s["combo_raw"] for s in scores]),
                "combo_norm": _rate(combo_after),
                "mean_prob_raw": round(float(np.mean([s["prob_raw"] for s in scores])), 4),
                "mean_prob_norm": round(float(np.mean([s["prob_norm"] for s in scores])), 4),
                "type_acc": type_acc,
                "recovery": round(float(recovery), 4),
                "flip": _rate(flips),
            })
            rows.append({
                "family": family, "strength": STRENGTH_NAME[level], "set": "normal", "n": len(normal),
                "rule_raw": _rate([s["rule_raw"] for s in scores_n]),
                "rule_norm": _rate([s["rule_norm"] for s in scores_n]),
                "bert_raw": _rate([s["bert_raw"] for s in scores_n]),
                "bert_norm": _rate([s["bert_norm"] for s in scores_n]),
                "combo_raw": _rate([s["combo_raw"] for s in scores_n]),
                "combo_norm": _rate([s["combo_norm"] for s in scores_n]),
                "mean_prob_raw": round(float(np.mean([s["prob_raw"] for s in scores_n])), 4),
                "mean_prob_norm": round(float(np.mean([s["prob_norm"] for s in scores_n])), 4),
                "type_acc": None, "recovery": None, "flip": None,
            })
            print(f"  {family:<12} {STRENGTH_NAME[level]:<7} "
                  f"combo raw={rows[-2]['combo_raw']:.3f} norm={rows[-2]['combo_norm']:.3f} "
                  f"type={type_acc:.3f}")

    print("[4/4] writing artefacts ...")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "sweep.csv"), index=False, encoding="utf-8-sig")

    fraud_df = df[df["set"] == "fraud"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for family in [f for f, _, _ in FAMILIES]:
        sub = fraud_df[fraud_df["family"] == family]
        if sub.empty:
            continue
        ax.plot([STRENGTH_NAME[l] for l in range(1, len(sub) + 1)], sub["combo_norm"],
                marker="o", label=family)
    ax.set_ylabel("Detection rate after canonicalisation")
    ax.set_xlabel("Strength")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("L1+L2 detection under multi-strength perturbation (n=173 fraud)")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_sweep.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    groups = fraud_df[fraud_df["strength"] != "clean"]
    labels_x = [f"{r.family}\n{r.strength}" for r in groups.itertuples()]
    x = np.arange(len(groups))
    ax.bar(x - 0.2, groups["combo_raw"], 0.4, label="Raw (no normalisation)")
    ax.bar(x + 0.2, groups["combo_norm"], 0.4, label="After canonicalisation")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, rotation=90, fontsize=7)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Detection rate")
    ax.set_title("Effect of canonicalisation per family and strength")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_norm_gain.png"), dpi=180)
    plt.close(fig)

    summary = {
        "seed": SEED,
        "n_fraud": len(fraud), "n_normal": len(normal),
        "backends": {"binary": ml_classifier.backend(), "type": fraud_type_classifier.is_available()},
        "thresholds": {"high_fraud": ml_classifier.HIGH_FRAUD, "low_fraud": ml_classifier.LOW_FRAUD},
        "clean": {
            "fraud": rows[0], "normal": rows[1],
            "type_accuracy": clean_type_acc,
        },
        "worst_combo_norm": fraud_df.sort_values("combo_norm").head(5)[
            ["family", "strength", "combo_norm", "combo_raw", "type_acc", "flip"]
        ].to_dict("records"),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "sweep_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary["clean"], ensure_ascii=False, indent=1))
    print("written:", out_dir)
    return summary


# --------------------------------------------------------------------------
# Adaptive white-box attack
# --------------------------------------------------------------------------

def _chinese_candidates(tokenizer, texts, top_k: int = 4000):
    """Most frequent single-character Chinese tokens in the corpus vocabulary."""
    counts: dict[str, int] = {}
    for text in texts[:2000]:
        for ch in text:
            if "\u4e00" <= ch <= "\u9fff":
                counts[ch] = counts.get(ch, 0) + 1
    chars = sorted(counts, key=counts.get, reverse=True)[:top_k]
    ids = [tokenizer.convert_tokens_to_ids(ch) for ch in chars]
    ids = [i for i in ids if isinstance(i, int) and i != tokenizer.unk_token_id]
    return torch_tensor(ids)


def torch_tensor(ids):
    import torch

    return torch.tensor(ids, dtype=torch.long)


def run_adaptive(out_dir: str, n_samples: int = 173, rates=(0.05, 0.10, 0.20)) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ml_classifier.BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(ml_classifier.BERT_DIR).to(device).eval()
    print(f"attack model: {ml_classifier.BERT_DIR} on {device}")

    print("[1/3] loading held-out fraud messages ...")
    fraud, _, _ = load_eval_sets()
    rng = random.Random(SEED)
    fraud = rng.sample(fraud, min(n_samples, len(fraud)))

    candidate_ids = _chinese_candidates(tokenizer, fraud).to(device)
    embedding = model.get_input_embeddings()
    cand_emb = embedding(candidate_ids).detach()  # [K, H]

    def prob_fraud(text: str) -> float:
        enc = tokenizer(text, truncation=True, padding=True, max_length=64, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        return float(torch.softmax(logits, dim=-1)[0, 1])

    rows = []
    print(f"[2/3] screening {len(fraud)} messages for the attack set ...")
    screened = []
    for idx, text in enumerate(fraud):
        p = prob_fraud(text)
        if p >= ml_classifier.HIGH_FRAUD:
            screened.append((idx, text, p))
    print(f"  auto-flagged above {ml_classifier.HIGH_FRAUD}: {len(screened)}/{len(fraud)}")
    if not screened:
        raise SystemExit("no message is auto-flagged; the attack has no baseline to remove")

    print(f"[2/3] attacking at {len(rates)} budgets ...")
    for rate in rates:
        for idx, text, base_prob in screened:
            enc = tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention = enc["attention_mask"].to(device)
            tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
            viable = [i for i, tok in enumerate(tokens) if "\u4e00" <= tok <= "\u9fff"]
            budget = max(1, int(math.ceil(rate * max(len(viable), 1))))
            if not viable:
                continue

            embeds = embedding(input_ids).detach()
            embeds.requires_grad_(True)
            logits = model(inputs_embeds=embeds, attention_mask=attention).logits
            loss = logits[0, 1]
            model.zero_grad()
            loss.backward()
            grad = embeds.grad[0]  # [L, H]

            scores = cand_emb @ grad.T  # [K, L]
            best_score, best_cand = scores.min(dim=0)
            order = sorted(viable, key=lambda i: float(best_score[i]))[:budget]
            new_ids = input_ids.clone()
            for pos in order:
                new_ids[0, pos] = candidate_ids[int(best_cand[pos])]

            attacked = tokenizer.decode(new_ids[0], skip_special_tokens=True)
            attacked_prob = prob_fraud(attacked)
            rule = fraud_detector._run_rule_engine(canonicalize(attacked))
            type_before = fraud_type_classifier.classify_type(canonicalize(text)) or {}
            type_after = fraud_type_classifier.classify_type(canonicalize(attacked)) or {}
            rows.append({
                "rate": rate, "index": idx, "n_chars": len(viable), "budget": budget,
                "original": text, "attacked": attacked,
                "base_prob": round(base_prob, 4), "attacked_prob": round(attacked_prob, 4),
                "evaded_band": bool(attacked_prob < ml_classifier.HIGH_FRAUD),
                "flipped": bool(attacked_prob < 0.5),
                "rule_still_catches": bool(rule and rule.get("is_fraud")),
                "type_before": type_before.get("fraud_type", ""),
                "type_after": type_after.get("fraud_type", ""),
                "changed": attacked != text,
            })
        part = pd.DataFrame([r for r in rows if r["rate"] == rate])
        print(f"  rate={rate:.2f} band-evasion={part['evaded_band'].mean():.3f} "
              f"label-flip={part['flipped'].mean():.3f} "
              f"rule-survival={part['rule_still_catches'].mean():.3f}")

    print("[3/3] writing artefacts ...")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "adaptive.csv"), index=False, encoding="utf-8-sig")

    agg = df.groupby("rate").agg(
        n=("index", "count"),
        mean_base_prob=("base_prob", "mean"),
        mean_attacked_prob=("attacked_prob", "mean"),
        band_evasion=("evaded_band", "mean"),
        label_flip=("flipped", "mean"),
        rule_survival=("rule_still_catches", "mean"),
        mean_budget=("budget", "mean"),
    ).reset_index()
    agg.to_csv(os.path.join(out_dir, "adaptive_summary.csv"), index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(agg["rate"], agg["band_evasion"], marker="o", label="P(fraud) < 0.95 (band evasion)")
    ax.plot(agg["rate"], agg["label_flip"], marker="s", label="P(fraud) < 0.5 (label flip)")
    ax.set_xlabel("Fraction of characters substituted")
    ax.set_ylabel("Attack success rate")
    ax.set_ylim(0, 1.02)
    ax.set_title("White-box gradient attack on the binary classifier")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_adaptive.png"), dpi=180)
    plt.close(fig)

    summary = {
        "n_screened": len(fraud), "n_attacked": len(screened), "seed": SEED,
        "model": ml_classifier.BERT_DIR,
        "per_budget": agg.round(4).to_dict("records"),
        "note": "Only messages already auto-flagged above the 0.95 band are attacked. Candidates are "
                "restricted to the 4,000 most frequent Chinese characters in the sampled messages; "
                "substitutions are chosen by embedding-gradient descent on the fraud logit.",
    }
    with open(os.path.join(out_dir, "adaptive_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary["per_budget"], ensure_ascii=False, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sweep", "adaptive"], default="sweep")
    parser.add_argument("--n", type=int, default=N_FRAUD)
    args = parser.parse_args()
    if args.mode == "sweep":
        run_sweep(OUT_DIR)
    else:
        run_adaptive(OUT_DIR, n_samples=args.n)


if __name__ == "__main__":
    main()