# -*- coding: utf-8 -*-
"""Deterministic text canonicalisation shared by every detection layer.

The goal is not to "understand" a message but to remove surface variation that
is cheap for an attacker to introduce and irrelevant to intent:

  * Unicode compatibility forms (full-width ASCII, Kangxi radicals, maths
    alphanumerics) via NFKC
  * zero-width and other format characters
  * emoji and decorative symbols
  * Cyrillic / Greek / Latin confusables
  * traditional script (OpenCC t2s)
  * keyword splitting with spaces, dots, hyphens or underscores
  * redundant whitespace

It deliberately does NOT try to repair deletion, paraphrase or cross-family
blending: those are information-destroying and must be handled by the learned
layers.  The function is deterministic and idempotent.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Set, Tuple

try:  # OpenCC is optional; without it traditional text is left untouched.
    from opencc import OpenCC

    _T2S = OpenCC("t2s")
except Exception:  # pragma: no cover - exercised only when OpenCC is absent
    _T2S = None


# --------------------------------------------------------------------------
# 1. Character-level canonicalisation
# --------------------------------------------------------------------------

# Format characters that NFKC does not remove.
_FORMAT_CODEPOINTS = {
    0x00AD,  # soft hyphen
    0x200B,  # zero-width space
    0x200C,  # zero-width non-joiner
    0x200D,  # zero-width joiner
    0x200E,  # left-to-right mark
    0x200F,  # right-to-left mark
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # bidi controls
    0x2060, 0x2061, 0x2062, 0x2063, 0x2064,  # invisible operators
    0xFEFF,  # BOM / zero-width no-break space
    0xE0001,  # language tag
}
_FORMAT_RANGES = ((0xE0020, 0xE007F),)  # tag characters
_EMOJI_RANGES = (
    (0x1F000, 0x1FAFF),
    (0x2600, 0x27BF),
    (0xFE00, 0xFE0F),
    (0x1F1E6, 0x1F1FF),
)


def _is_format_or_symbol(ch: str) -> bool:
    cp = ord(ch)
    if cp in _FORMAT_CODEPOINTS:
        return True
    for lo, hi in _FORMAT_RANGES:
        if lo <= cp <= hi:
            return True
    for lo, hi in _EMOJI_RANGES:
        if lo <= cp <= hi:
            return True
    cat = unicodedata.category(ch)
    # Cf = format, Cs/Co/Cn = surrogates/private/unassigned,
    # So/Sk = symbols and modifier symbols (emoji, dingbats, stars).
    return cat in {"Cf", "Cs", "Co", "Cn", "So", "Sk"}


# Cyrillic / Greek / Latin lookalikes that NFKC does not fold.
_CONFUSABLES = {
    # Cyrillic lower-case
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "і": "i", "ѕ": "s", "ј": "j", "һ": "h", "ԁ": "d",
    "ӏ": "l", "ԛ": "q", "ԝ": "w", "ѵ": "v", "к": "k", "м": "m",
    "н": "h", "т": "t", "в": "b", "г": "r", "п": "n",
    # Cyrillic upper-case
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "У": "Y",
    "І": "I", "Ѕ": "S", "Ј": "J",
    # Greek
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v",
    "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "γ": "y",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I",
    "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
    "Υ": "Y", "Χ": "X",
}

_CONFUSABLE_TABLE = str.maketrans(_CONFUSABLES)


# Ideographic full stop used as a domain separator ("t。cn").  NFKC does not
# fold it, and replacing every "。" would rewrite ordinary Chinese sentences,
# so the substitution is restricted to positions between ASCII alphanumerics.
_IDEO_DOT_RE = re.compile(r"(?<=[A-Za-z0-9])。\.?(?=[A-Za-z0-9])")


def _strip_format_and_symbols(text: str) -> str:
    return "".join(ch for ch in text if not _is_format_or_symbol(ch))


# --------------------------------------------------------------------------
# 2. Split-keyword repair
# --------------------------------------------------------------------------

# A compact guard dictionary.  It contains the four-family vocabulary and the
# most common request phrases.  Terms shorter than two characters are ignored
# because joining them would create false positives.
DEFAULT_GUARD_TERMS: Tuple[str, ...] = (
    "安全账户", "转账", "冻结", "逮捕", "洗钱", "刷单", "中奖", "点击链接",
    "立即", "公安局", "检察院", "法院", "通缉", "涉嫌", "案件", "刑事",
    "涉案", "调查", "保密", "笔录", "取保候审", "资金清查", "监管账户",
    "验证码", "银行卡", "身份证", "手机号", "贷款", "额度", "征信",
    "无抵押", "低息", "免担保", "秒批", "放款", "客服", "退款", "理赔",
    "订单异常", "快递丢失", "赔偿", "误扣费", "自动续费", "会员扣款",
    "物流异常", "领导", "熟人", "同事", "老板", "借钱", "汇款", "垫付",
    "投资", "理财", "收益", "返利", "佣金", "兼职", "日赚", "刷信誉",
    "医疗保障", "医保", "积分", "兑换", "礼品", "红包", "链接", "网址",
    "短信", "电话", "短信验证", "屏幕共享", "远程控制", "安全中心",
)

_SEPARATOR_CLASS = r"[\s\.\-_·•*＊_]+"


def _build_repair_patterns(terms: Iterable[str]) -> List[Tuple[re.Pattern, str]]:
    patterns: List[Tuple[re.Pattern, str]] = []
    seen: Set[str] = set()
    for term in terms:
        if not term or len(term) < 2 or term in seen:
            continue
        seen.add(term)
        # Only allow separators between characters, never inside a character.
        body = _SEPARATOR_CLASS.join(re.escape(ch) for ch in term)
        patterns.append((re.compile(body), term))
    # Longer terms first so that "安全账户" is repaired before "账户".
    patterns.sort(key=lambda item: len(item[1]), reverse=True)
    return patterns


_DEFAULT_PATTERNS = _build_repair_patterns(DEFAULT_GUARD_TERMS)


def _repair_split_terms(text: str, patterns: List[Tuple[re.Pattern, str]]) -> str:
    for pattern, replacement in patterns:
        text = pattern.sub(replacement, text)
    return text


# --------------------------------------------------------------------------
# 3. Scheme-less domains (detection only; text is not rewritten)
# --------------------------------------------------------------------------

_DOMAIN_RE = re.compile(
    r"(?<![A-Za-z0-9@])"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:com|cn|net|org|xyz|top|vip|cc|io|info|shop|club|live|link|site|online|tech|biz|me|tv|co)\b"
    r"(?:/[^\s，。！？；：、\"'（）()\[\]【】<>]*)?",
    re.IGNORECASE,
)
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s]+")


def find_scheme_less_domains(text: str) -> List[str]:
    """Return scheme-less domains such as ``t.cn/AbC123`` found in *text*."""
    return [m.group(0) for m in _DOMAIN_RE.finditer(text or "")]


def find_any_url(text: str) -> List[str]:
    text = text or ""
    return _SCHEME_RE.findall(text) + find_scheme_less_domains(text)


# --------------------------------------------------------------------------
# 4. Public API
# --------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")


def canonicalize_with_ops(
    text: str,
    guard_terms: Iterable[str] | None = None,
) -> Tuple[str, List[str]]:
    """Return ``(canonical_text, applied_operations)``.

    ``applied_operations`` is a short machine-readable list for audit logs; it
    records which stages actually changed the string, not which stages ran.
    """
    if not isinstance(text, str) or not text:
        return "", []

    ops: List[str] = []
    current = text

    normalized = unicodedata.normalize("NFKC", current)
    if normalized != current:
        ops.append("nfkc")
        current = normalized

    dot_folded = _IDEO_DOT_RE.sub(".", current)
    if dot_folded != current:
        ops.append("ideographic_dot_fold")
        current = dot_folded

    stripped = _strip_format_and_symbols(current)
    if stripped != current:
        ops.append("strip_format_and_symbols")
        current = stripped

    folded = current.translate(_CONFUSABLE_TABLE)
    if folded != current:
        ops.append("confusable_fold")
        current = folded

    if _T2S is not None:
        simplified = _T2S.convert(current)
        if simplified != current:
            ops.append("traditional_to_simplified")
            current = simplified

    patterns = (
        _DEFAULT_PATTERNS
        if guard_terms is None
        else _build_repair_patterns(tuple(DEFAULT_GUARD_TERMS) + tuple(guard_terms))
    )
    repaired = _repair_split_terms(current, patterns)
    if repaired != current:
        ops.append("split_keyword_repair")
        current = repaired

    collapsed = _WHITESPACE_RE.sub(" ", current).strip()
    if collapsed != current:
        ops.append("whitespace_collapse")
        current = collapsed

    return current, ops


def canonicalize(text: str, guard_terms: Iterable[str] | None = None) -> str:
    """Return only the canonical string."""
    return canonicalize_with_ops(text, guard_terms=guard_terms)[0]