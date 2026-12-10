# -*- coding: utf-8 -*-
"""对抗鲁棒性演示：六种混淆变换 + 规则层/ML 层对照。

只运行确定性可复现的两层（L1 规则引擎 + L2 BERT/TF-IDF），
不调用 LLM，保证演示响应稳定、毫秒级返回。
"""
import random
import re

import fraud_detector
import ml_classifier

try:
    from opencc import OpenCC
    _S2T = OpenCC("s2t")
except Exception:  # OpenCC 未安装时降级为原样返回
    _S2T = None

# 与论文实验保持一致的康熙部首映射（视觉近似、码点不同）
RADICALS = {
    "一": "⼀", "丨": "⼁", "丶": "⼂", "丿": "⼃", "乙": "⼄", "亅": "⼅",
    "二": "⼆", "亠": "⼇", "人": "⼈", "儿": "⼉", "入": "⼊", "八": "⼋",
    "冂": "⼌", "冖": "⼍", "冫": "⼎", "几": "⼏", "凵": "⼐", "刀": "⼑",
    "力": "⼒", "勹": "⼓", "匕": "⼔", "匚": "⼕", "匸": "⼖", "十": "⼗",
    "卜": "⼘", "卩": "⼙", "厂": "⼚", "厶": "⼛", "又": "⼜", "口": "⼝",
    "囗": "⼞", "土": "⼟", "士": "⼠", "夂": "⼡", "夊": "⼢", "夕": "⼣",
    "大": "⼤", "女": "⼥", "子": "⼦", "宀": "⼧", "寸": "⼨", "小": "⼩",
    "尢": "⼪", "尸": "⼫", "屮": "⼬", "山": "⼭", "巛": "⼮", "工": "⼯",
    "己": "⼰", "巾": "⼱", "干": "⼲", "幺": "⼳", "广": "⼴", "廴": "⼵",
    "廾": "⼶", "弋": "⼷", "弓": "⼸", "彐": "⼹", "彡": "⼺", "彳": "⼻",
    "心": "⼼", "戈": "⼽", "戶": "⼾", "手": "⼿", "支": "⽀", "攴": "⽁",
    "文": "⽂", "斗": "⽃", "斤": "⽄", "方": "⽅", "无": "⽆", "日": "⽇",
    "曰": "⽈", "月": "⽉", "木": "⽊", "欠": "⽋", "止": "⽌", "歹": "⽍",
    "殳": "⽎", "毋": "⽏", "比": "⽐", "毛": "⽑", "氏": "⽒", "气": "⽓",
    "水": "⽔", "火": "⽕", "爪": "⽖", "父": "⽗", "爻": "⽘", "爿": "⽙",
    "片": "⽚", "牙": "⽛", "牛": "⽜", "犬": "⽝", "玄": "⽞", "玉": "⽟",
    "瓜": "⽠", "瓦": "⽡", "甘": "⽢", "生": "⽣", "用": "⽤", "田": "⽥",
    "疋": "⽦", "疒": "⽧", "癶": "⽨", "白": "⽩", "皮": "⽪", "皿": "⽫",
    "目": "⽬", "矛": "⽭", "矢": "⽮", "石": "⽯", "示": "⽰", "禸": "⽹",
    "禾": "⽺", "穴": "⽻", "立": "⽼", "竹": "⽽", "米": "⽾", "糸": "⽿",
    "缶": "⾀", "网": "⾁", "羊": "⾂", "羽": "⾃", "老": "⾄", "而": "⾅",
    "耒": "⾆", "耳": "⾇", "聿": "⾈", "肉": "⾉", "臣": "⾊", "自": "⾋",
    "至": "⾌", "臼": "⾍", "舌": "⾎", "舛": "⾏", "舟": "⾐", "艮": "⾑",
    "色": "⾒", "艸": "⾓", "虍": "⾔", "虫": "⾕", "血": "⾖", "行": "⾗",
    "衣": "⾘", "襾": "⾙", "見": "⾚", "角": "⾛", "言": "⾜", "谷": "⾝",
    "豆": "⾞", "豕": "⾟", "豸": "⾠", "貝": "⾡", "赤": "⾢", "走": "⾣",
    "足": "⾤", "身": "⾥", "車": "⾦", "辛": "⾧", "辰": "⾨", "辵": "⾩",
    "邑": "⾪", "酉": "⾫", "釆": "⾬", "里": "⾭", "金": "⾮", "長": "⾯",
    "門": "⾰", "阜": "⾱", "隶": "⾲", "隹": "⾳", "雨": "⾴", "靑": "⾵",
    "非": "⾶", "面": "⾷", "革": "⾸", "韋": "⾹", "韭": "⾺", "音": "⾻",
    "頁": "⾼", "風": "⾽", "飛": "⾾", "食": "⾿", "首": "⽀", "馬": "⽁",
    "骨": "⽂", "高": "⽃", "髟": "⽄", "鬥": "⽅", "鬯": "⽆", "鬲": "⽇",
    "鬼": "⽈", "魚": "⽉", "鳥": "⽊", "鹵": "⽋", "鹿": "⽌", "麥": "⽍",
    "麻": "⽎", "黃": "⽏", "黍": "⽐", "黑": "⽑", "黹": "⽒", "黽": "⽓",
    "鼎": "⽔", "鼓": "⽕", "鼠": "⽖", "鼻": "⽗", "齊": "⽘", "齒": "⽙",
    "龍": "⽚", "龜": "⽛", "龠": "⽜",
}


def p_homoglyph(text: str, rng: random.Random) -> str:
    """全角字母/数字 + 康熙部首替换，绕过精确字符串匹配。"""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x21 <= code <= 0x7E:
            out.append(chr(code + 0xFEE0))
        elif ch in RADICALS and rng.random() < 0.35:
            out.append(RADICALS[ch])
        elif ch == " ":
            out.append("\u3000")
        else:
            out.append(ch)
    return "".join(out)


def p_zero_width(text: str, rng: random.Random) -> str:
    """每 3 个字符插入一个零宽空格，破坏关键词连续性。"""
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        if ch != " " and i % 3 == 2:
            out.append("\u200b")
    return "".join(out)


def p_spaces(text: str, rng: random.Random) -> str:
    """在关键词内部插入空格（“转 账”“冻 结”）。"""
    changed = False
    all_kw = []
    for kws in fraud_detector.RULE_KEYWORDS.values():
        all_kw.extend(kws)
    for kw in all_kw:
        if kw in text:
            text = text.replace(kw, " ".join(kw))
            changed = True
    if not changed and len(text) > 8:
        head, tail = text[:8], text[8:]
        text = " ".join(head) + tail
    return text


def p_traditional(text: str, rng: random.Random) -> str:
    """简体转繁体。"""
    return _S2T.convert(text) if _S2T else text


def p_emoji(text: str, rng: random.Random) -> str:
    """每 8 个字符插入一个 emoji，干扰分词。"""
    out = []
    for i, ch in enumerate(text):
        out.append(ch)
        if ch != " " and i % 8 == 7:
            out.append("\U0001F60A")
    return "".join(out)


def p_shortlink(text: str, rng: random.Random) -> str:
    """把长链接/网址替换为短链形态，并做 hxxp 变形。"""
    if "链接" not in text and "网址" not in text and not re.search(r"https?://", text):
        return text
    text = text.replace("点击链接", "点击 t.cn/AbC123")
    text = text.replace("链接", "t.cn/AbC123")
    text = text.replace("网址", "t.cn/AbC123")
    text = re.sub(r"https?://", "hxxp://", text)
    return text


PERTURBATIONS = [
    ("Homoglyph", "Full-width characters + Kangxi radicals", p_homoglyph),
    ("Zero-width", "Zero-width space insertion", p_zero_width),
    ("Spaces", "Spaces inside keywords", p_spaces),
    ("Traditional", "Simplified to traditional Chinese", p_traditional),
    ("Emoji", "Emoji insertion", p_emoji),
    ("Short link", "Short-link / hxxp rewriting", p_shortlink),
]


def analyze(text: str) -> dict:
    """规则层 + ML 层各自给出判定，便于前后对照。"""
    rule = fraud_detector._run_rule_engine(text)
    try:
        prob = float(ml_classifier.predict_proba(text))
    except Exception:
        prob = 0.5
    return {
        "rule_triggered": rule is not None,
        "rule_is_fraud": bool(rule and rule.get("is_fraud")),
        "rule_type": (rule or {}).get("fraud_type", ""),
        "rule_score": (rule or {}).get("rule_score", 0),
        "matched_rules": (rule or {}).get("matched_rules", []),
        "normal_hits": (rule or {}).get("normal_hits", 0),
        "ml_probability": round(prob, 4),
        "ml_is_fraud": prob >= 0.5,
        "ml_backend": ml_classifier.backend() or "none",
    }


def run_demo(sms_text: str, seed: int = 20261111) -> dict:
    rng = random.Random(seed)
    original = analyze(sms_text)
    variants = []
    for name, desc, fn in PERTURBATIONS:
        try:
            mutated = fn(sms_text, rng)
        except Exception as e:
            variants.append({"name": name, "description": desc, "error": str(e)})
            continue
        variants.append({
            "name": name,
            "description": desc,
            "text": mutated,
            "changed": mutated != sms_text,
            "analysis": analyze(mutated),
        })
    return {
        "sms_text": sms_text,
        "original": original,
        "variants": variants,
        "note": "Rule engine and ML classifier only — no LLM. The random seed is fixed, "
                "so the transforms are reproducible. This live demo applies six transforms at "
                "a fixed strength; the full evaluation covers nine obfuscation families at "
                "three strengths.",
    }