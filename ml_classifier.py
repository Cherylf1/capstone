# -*- coding: utf-8 -*-
"""
Lightweight middle layer of the 3-stage pipeline.
Priority: fine-tuned BERT (models/bert-sms-fraud-v2/) -> TF-IDF+LR (models/sms_lr.joblib) -> escalate.
- High-confidence samples are decided here; uncertain ones escalate to LLM.
- If no model loads, degrades gracefully (always escalate -> LLM).
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BERT_DIR = os.path.join(BASE_DIR, "models", "bert-sms-fraud-v2")
LR_PATH = os.path.join(BASE_DIR, "models", "sms_lr.joblib")

# Decision thresholds on P(fraud)
HIGH_FRAUD = 0.95   # 提高阈值：P(fraud) >= 0.95 才直接判诈骗（更保守，减少误报）
LOW_FRAUD = 0.05    # 降低阈值：P(fraud) <= 0.05 才直接判正常

# 短文本极端概率校准：
# BERT 对很短的句子容易给出 0.00 / 1.00 的极端概率，把模型的不确定性
# 压成了确定性。当短文本同时存在规则信号时，把极端概率收回到
# (LOW_FRAUD, HIGH_FRAUD) 升级带，交给 L3 复核。
SHORT_TEXT_MAX = 40
SHORT_CALIB_FLOOR = 0.06
SHORT_CALIB_CEIL = 0.94


def calibrate_probability(p: float, text: str, has_rule_signal: bool = False) -> float:
    """短文本 + 规则信号时，把 0.00/1.00 的极端概率收回升级带。"""
    compact = (text or "").strip()
    if not has_rule_signal or len(compact) > SHORT_TEXT_MAX:
        return p
    if p <= LOW_FRAUD:
        return SHORT_CALIB_FLOOR
    if p >= HIGH_FRAUD:
        return SHORT_CALIB_CEIL
    return p

# --- BERT (primary) ---
_bert = None
_bert_tok = None
# --- TF-IDF+LR (fallback) ---
_lr = None
_backend = None  # 'bert' | 'lr' | None

def _load_bert():
    global _bert, _bert_tok
    if _bert is not None:
        return True
    if not os.path.isdir(BERT_DIR):
        return False
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        _bert_tok = AutoTokenizer.from_pretrained(BERT_DIR)
        _bert = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
        _bert.eval()
        return True
    except Exception:
        _bert = None
        _bert_tok = None
        return False

def _load_lr():
    global _lr
    if _lr is not None:
        return True
    try:
        import joblib
        _lr = joblib.load(LR_PATH)
        return True
    except Exception:
        _lr = None
        return False

def _init():
    global _backend
    if _backend is not None:
        return _backend
    if _load_bert():
        _backend = "bert"
    elif _load_lr():
        _backend = "lr"
    else:
        _backend = None
    return _backend

def is_available():
    return _init() is not None

def backend():
    return _init()

def predict_proba(text: str) -> float:
    """Return P(fraud) in [0,1]. 0.5 if no model."""
    be = _init()
    if be == "bert":
        try:
            import torch
            enc = _bert_tok(text, truncation=True, padding=True, max_length=64, return_tensors="pt")
            with torch.no_grad():
                out = _bert(**enc)
            return float(out.logits.softmax(-1)[0, 1])
        except Exception:
            return 0.5
    if be == "lr":
        try:
            return float(_lr.predict_proba([text])[0][1])
        except Exception:
            return 0.5
    return 0.5

def classify(text: str, has_rule_signal: bool = False) -> dict:
    """
    Returns dict: is_fraud, confidence, escalate, layer ('ml' / 'ml_escalate').
    """
    raw_p = predict_proba(text)
    p = calibrate_probability(raw_p, text, has_rule_signal)
    tag = f"ml_{_backend or 'none'}"
    base = {
        "probability": round(p, 4),
        "raw_probability": round(raw_p, 4),
        "calibrated": p != raw_p,
        "backend": _backend or "none",
    }
    if p >= HIGH_FRAUD:
        return {**base, "is_fraud": True, "confidence": round(p, 3), "escalate": False, "layer": tag}
    if p <= LOW_FRAUD:
        return {**base, "is_fraud": False, "confidence": round(1 - p, 3), "escalate": False, "layer": tag}
    return {**base, "is_fraud": p >= 0.5, "confidence": round(p, 3), "escalate": True, "layer": tag + "_escalate"}
