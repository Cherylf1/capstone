# -*- coding: utf-8 -*-
"""四分类诈骗类型判定（第二级类型判定）。

当二分类检测（规则 / BERT）判定为诈骗、但没有给出细分类型
（例如 "Suspicious"）时，用本模块把短信归入以下四类之一：
    Impersonating Police / Loan Scam /
    Impersonating Customer Service / Impersonating Acquaintance
"""
import os

import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_type_clf_v2.joblib")

# 与 sample/label01~04 对应的四类，系统对外的类型口径
CATEGORIES = [
    "Impersonating Police",
    "Loan Scam",
    "Impersonating Customer Service",
    "Impersonating Acquaintance",
]

_model = None
_load_attempted = False


def _load():
    global _model, _load_attempted
    if _load_attempted:
        return _model
    _load_attempted = True
    try:
        bundle = joblib.load(MODEL_PATH)
        _model = bundle["model"]
    except Exception:
        _model = None
    return _model


def is_available() -> bool:
    return _load() is not None


def classify_type(sms_text: str):
    """返回 {'fraud_type': str, 'confidence': float}；模型不可用时返回 None。"""
    model = _load()
    if model is None or not sms_text or not sms_text.strip():
        return None
    try:
        proba = model.predict_proba([sms_text])[0]
        index = int(proba.argmax())
        # 必须使用模型自身的 classes_ 顺序：sklearn 会按字母序重排类别
        classes = list(model.classes_)
        return {
            "fraud_type": str(classes[index]),
            "confidence": round(float(proba[index]), 3),
        }
    except Exception:
        return None
