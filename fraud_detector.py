# fraud_detector.py
# 三层检测引擎（规则引擎 → ML分类 → LLM兜底）+ 鲁棒文本预处理 + 动态0-100风险评分
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import json
import re
import os
import difflib

from text_normalizer import canonicalize as _canonicalize

# RAG 检索增强（可选，离线模式下自动降级）
try:
    import rag_engine
    RAG_AVAILABLE = True
except Exception:
    RAG_AVAILABLE = False

# 轻量 ML 分类层（TF-IDF + LogisticRegression，三级流水线中间层）
try:
    import ml_classifier
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

# 四分类类型判定（规则/ML 判为诈骗但未细分时的第二级判定）
try:
    import fraud_type_classifier
    TYPE_CLASSIFIER_AVAILABLE = True
except Exception:
    TYPE_CLASSIFIER_AVAILABLE = False


FRAUD_TYPE_LABELS = (
    "Impersonating Police",
    "Loan Scam",
    "Impersonating Customer Service",
    "Impersonating Acquaintance",
)

# 四分类模型不可用时的关键词兜底（顺序即优先级，命中数最多的类别胜出）
_HEURISTIC_TYPE_KEYWORDS = (
    ("Impersonating Police", (
        "公安", "警察", "警官", "洗钱", "安全账户", "通缉", "逮捕",
        "法院", "检察院", "涉案", "传票", "资金审查", "涉嫌",
    )),
    ("Loan Scam", (
        "贷款", "额度", "放款", "无抵押", "低息", "借款", "提额",
        "征信", "分期", "刷流水", "利率",
    )),
    ("Impersonating Customer Service", (
        "客服", "快递", "包裹", "物流", "退款", "理赔", "订单",
        "淘宝", "抖音", "拼多多", "京东", "会员", "扣费",
    )),
    ("Impersonating Acquaintance", (
        "我是", "换号", "周转", "借钱", "老同学", "领导",
        "亲戚", "手机没电", "转账给我",
    )),
)


def _heuristic_type(sms_text: str) -> str:
    """关键词兜底分类，保证结果落在四类之内，绝不返回 Suspicious。"""
    text = (sms_text or "").lower()
    best_type, best_hits = "Impersonating Customer Service", 0
    for ftype, keywords in _HEURISTIC_TYPE_KEYWORDS:
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_type, best_hits = ftype, hits
    return best_type


def _refine_fraud_type(sms_text: str, current_type: str) -> str:
    """把诈骗类型统一收敛到四类。

    规则引擎/LLM 可能给出 Suspicious、Phishing Link 等本数据集之外的标签，
    这里统一交给四分类模型重新判定；模型不可用或报错时走关键词兜底，
    保证前端只会出现四类之一。
    """
    if current_type in FRAUD_TYPE_LABELS:
        return current_type
    if TYPE_CLASSIFIER_AVAILABLE:
        try:
            result = fraud_type_classifier.classify_type(sms_text)
            if result and result.get("fraud_type") in FRAUD_TYPE_LABELS:
                return result["fraud_type"]
        except Exception:
            pass
    return _heuristic_type(sms_text)


# ========== 创新点1：鲁棒文本预处理（借鉴 UAV 图像鲁棒分割思想）==========
# 诈骗分子常用同形字、全角字符、插入空格/符号来规避关键词检测。
# 这里做"文本分割-归一化-重建"，相当于对噪声文本做鲁棒特征提取。

# 同形字/混淆字符映射（诈骗分子常用的视觉替换）
HOMOGLYPH_MAP = {
    "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
    "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
    "ｏ": "o", "Ｏ": "O", "ｌ": "l", "Ｉ": "I", "ｉ": "i",
    "ａ": "a", "Ａ": "A", "ｅ": "e", "Ｅ": "E", "ｓ": "s", "Ｓ": "S",
    "ｔ": "t", "Ｔ": "T", "ｎ": "n", "Ｎ": "N",
    "ｂ": "b", "Ｂ": "B", "ｃ": "c", "Ｃ": "C", "ｄ": "d", "Ｄ": "D",
    "ｆ": "f", "Ｆ": "F", "ｇ": "g", "Ｇ": "G", "ｈ": "h", "Ｈ": "H",
    "ｊ": "j", "Ｊ": "J", "ｋ": "k", "Ｋ": "K", "ｍ": "m", "Ｍ": "M",
    "ｐ": "p", "Ｐ": "P", "ｑ": "q", "Ｑ": "Q", "ｒ": "r", "Ｒ": "R",
    "ｕ": "u", "Ｕ": "U", "ｖ": "v", "Ｖ": "V", "ｗ": "w", "Ｗ": "W",
    "ｘ": "x", "Ｘ": "X", "ｙ": "y", "Ｙ": "Y", "ｚ": "z", "Ｚ": "Z",
    "＋": "+", "－": "-", "＝": "=", "（": "(", "）": ")",
    "【": "[", "】": "]", "《": "<", "》": ">",
    "．": ".", "，": ",", "。": ".", "！": "!", "？": "?",
    "：": ":", "；": ";", "“": '"', "”": '"', "‘": "'", "’": "'",
    "\u3000": " ",  # 全角空格
}

# 常见的"拆字混淆"模式：在关键词中间插入空格、点、横线
OBFUSCATION_PATTERNS = [
    (r"安[\s\.\-_]*全[\s\.\-_]*账[\s\.\-_]*户", "安全账户"),
    (r"转[\s\.\-_]*账", "转账"),
    (r"冻[\s\.\-_]*结", "冻结"),
    (r"逮[\s\.\-_]*捕", "逮捕"),
    (r"洗[\s\.\-_]*钱", "洗钱"),
    (r"刷[\s\.\-_]*单", "刷单"),
    (r"中[\s\.\-_]*奖", "中奖"),
    (r"点[\s\.\-_]*击[\s\.\-_]*链[\s\.\-_]*接", "点击链接"),
    (r"立[\s\.\-_]*即", "立即"),
]


def robust_normalize(text: str) -> str:
    """确定性文本归一化（保留旧函数名以兼容调用方）。

    实际实现位于 ``text_normalizer.canonicalize``：NFKC、格式字符/emoji
    删除、confusable 折叠、OpenCC 繁转简、拆词修复、空白折叠。
    返回归一化后的文本，原文由调用方保留用于展示与审计。
    """
    return _canonicalize(text)


# ========== 第一层：规则引擎配置 ==========

RULE_KEYWORDS = {
    "Impersonating Police": [
        "公安", "检察院", "法院", "逮捕", "洗钱", "安全账户", "通缉",
        "涉嫌", "案件", "刑事", "涉案", "调查", "保密", "笔录",
        "Police", "Procuratorate", "secure account", "money laundering", "arrest",
        "national police", "cyber crime", "public security", "supreme people",
        "fraud case", "drug trafficking", "illegal fundraising", "asset preservation",
        "arrest warrant", "transfer your funds", "do not contact", "investigating officer",
        "supervised account", "prove your innocence", "wanted for arrest"
    ],
    "Prize Scam": [
        "中奖", "奖品", "奖金", "恭喜", "抽奖", "领取", "幸运",
        "iPhone", "MacBook", "免费获得", "被选中", "中奖名单",
        "prize", "winner", "congratulations", "lucky draw",
        "grand prize", "cash prize", "claim your reward", "processing fee",
        "you have won", "selected as winner", "offer expires"
    ],
    "Brushing Job Scam": [
        "刷单", "兼职", "刷信誉", "刷钻", "返利", "日赚", "佣金",
        "足不出户", "日入", "垫付", "做任务", "刷好评",
        "brushing", "part-time", "rebate", "commission",
        "work from home", "earn per day", "online job", "positive reviews",
        "free trial", "recruiting agents"
    ],
    "Impersonating Customer Service": [
        "客服", "售后", "退款", "理赔", "订单异常", "快递丢失",
        "赔偿", "误扣费", "自动续费", "会员扣款", "物流异常",
        "customer service", "refund", "compensation", "order issue",
        "overcharge", "high-risk merchant", "system upgrade",
        "complete the refund", "service agent",
        "e-commerce support", "after-sales support", "billing error",
        "payment method", "offer expires", "bank details",
        "card information", "lost during shipping", "double compensation",
        "full refund", "pending refund", "receive the funds",
        "submit your", "verify your payment", "claim within"
    ],
    "Loan Scam": [
        "无抵押", "低息贷款", "贷款额度", "花呗", "借呗", "额度提升",
        "网贷", "免担保", "秒批", "放款", "征信修复",
        "loan", "mortgage-free", "credit line", "fast cash",
        "pre-approved", "low interest", "no collateral", "funds disbursed",
        "apply now", "exclusive offer"
    ],
    "Investment Scam": [
        "投资", "理财", "外汇", "期货", "炒股", "基金", "高收益",
        "稳赚不赔", "保本", "内幕", "老师带单", "杀猪盘", "虚拟货币",
        "investment", "forex", "stock", "crypto", "guaranteed return",
        "monthly returns", "vip group", "stock recommendation", "ai trading bot",
        "minimum deposit", "withdraw anytime", "signup bonus"
    ],
    "Phishing Link": [
        "点击链接", "登录验证", "账户异常", "冻结", "验证身份",
        "http://", "https://", "网址", "链接", "立即验证", "安全验证",
        "click link", "verify account", "account frozen", "verify identity",
        "suspended due to", "reactivate your account", "unauthorized transaction",
        "permanently closed", "enter your card", "verification code",
        "submit your bank", "card details", "payment information",
        "login to confirm", "security alert", "unusual activity"
    ],
    "Impersonating Acquaintance": [
        "我是你", "急需用钱", "汇款", "转账", "老朋友", "换号了",
        "孩子出事", "家人住院", "帮忙转", "临时周转",
        "urgent money", "transfer", "old friend",
        "car accident", "hospital deposit", "new phone number",
        "pay you back", "short notice"
    ],
    "Medical Insurance Scam": [
        "医保", "社保", "医保卡", "社保卡", "报销", "医保局",
        "社保中心", "医保账户", "社保卡异常", "医保冻结",
        "medical insurance", "social security", "reimbursement"
    ],
    "Points Redemption Scam": [
        "积分兑换", "积分过期", "积分清零", "兑换礼品", "兑换现金",
        "积分即将", "积分失效", "十万积分",
        "points redeem", "points expire", "reward points"
    ],
}

RULE_REGEX = [
    {"pattern": r"62\d{14,17}", "label": "Bank card number", "fraud_type": "Impersonating Police", "risk": "高", "weight": 3},
    {"pattern": r"https?://[^\s\u4e00-\u9fff]{5,}", "label": "External URL", "fraud_type": "Phishing Link", "risk": "中", "weight": 2},
    {"pattern": r"(?<![A-Za-z0-9@])(?:[A-Za-z0-9-]{1,63}\.)+(?:com|cn|net|org|xyz|top|vip|cc|io|info|shop|club|live|link|site|online|tech|biz|me|tv|co)(?:/[A-Za-z0-9._~%/?=&-]*)?", "label": "Scheme-less domain", "fraud_type": "Phishing Link", "risk": "中", "weight": 2},
    {"pattern": r"安全账户", "label": "Secure account phrasing", "fraud_type": "Impersonating Police", "risk": "高", "weight": 5},
    {"pattern": r"立即(转账|汇款|冻结|逮捕|提现)", "label": "Urgent action demand", "fraud_type": "Phishing Link", "risk": "高", "weight": 4},
    {"pattern": r"(点击|登陆|登录).{0,10}(链接|网址|网站)", "label": "Click URL instruction", "fraud_type": "Phishing Link", "risk": "中", "weight": 3},
    {"pattern": r"(日赚|日入|月入)\s*\d+", "label": "Too-good-to-be-true income", "fraud_type": "Brushing Job Scam", "risk": "高", "weight": 4},
    {"pattern": r"(提供|填写|告知|发送|报出|输入|说出).{0,12}(银行卡|卡号|验证码|短信验证码|支付密码)", "label": "Ask for card or code", "fraud_type": "Impersonating Customer Service", "risk": "高", "weight": 4},
    {"pattern": r"(?<![免无])(手续费|保证金|解冻费|工本费|会员费).{0,10}(元|转账|支付|缴纳)", "label": "Upfront fee demand", "fraud_type": "Loan Scam", "risk": "高", "weight": 4},
    {"pattern": r"账户.{0,4}(异常|风险|冻结)", "label": "Abnormal account claim", "fraud_type": "Phishing Link", "risk": "中", "weight": 4},
]

# ========== 规则层门槛与组合规则 ==========
# 统一门槛（与论文一致）：最高分类 >= 10 分，且至少 2 条证据，才由 L1 直接判定。
RULE_SCORE_GATE = 10
RULE_MIN_RULES = 2
# 未达门槛、但证据已足够强时，不允许 L2 把消息直接判为正常结案，强制 L3 复核。
RULE_FORCE_REVIEW_SCORE = 6
# L3 短文本护栏：少于 12 字、规则无证据、ML 非高置信时，
# 不单独采信 LLM 的诈骗判断，避免"妈，我到了"这类误报。
SHORT_TEXT_GUARD_LEN = 12

# 组合规则：单项都只是弱证据，组合起来才是明确话术。
COMBO_RULES = [
    {
        "label": "Parcel loss + refund + credential",
        "fraud_type": "Impersonating Customer Service",
        "weight": 10,
        "patterns": [
            r"(快递|包裹|物流|快件)",
            r"(丢失|遗失|理赔|赔偿)",
            r"(银行卡|卡号|验证码|支付密码|转账)",
        ],
    },
    {
        "label": "Link + credential request",
        "fraud_type": "Phishing Link",
        "weight": 10,
        "patterns": [
            r"(https?://|www\.|[A-Za-z0-9-]+\.(?:com|cn|net|org|xyz|top|vip|cc|io|info|shop|club|live|link|site|online|tech|biz|me|tv|co)\b)",
            r"(银行卡|卡号|验证码|支付密码|密码|身份信息)",
        ],
    },
    {
        "label": "Order anomaly + service QQ + refund",
        "fraud_type": "Impersonating Customer Service",
        "weight": 10,
        "patterns": [
            r"订单.{0,6}(异常|问题|失效|取消|冻结)",
            r"(客服|QQ|微信)",
            r"(退款|退货|理赔|返现)",
        ],
    },
    {
        "label": "Court summons + short link",
        "fraud_type": "Impersonating Police",
        "weight": 10,
        "patterns": [
            r"(法院|检察院|公安|传票|逮捕令|立案|涉案)",
            r"(https?://|www\.|t\.cn|dwz\.cn|bit\.ly|url\.cn|[A-Za-z0-9-]+\.(?:com|cn|net|org|xyz|top|vip|cc|io|info|shop|club|live|link|site|online|tech|biz|me|tv|co)\b)",
        ],
    },
    {
        "label": "Parcel loss + compensation",
        "fraud_type": "Impersonating Customer Service",
        "weight": 10,
        "patterns": [
            r"(快递|包裹|物流|快件)",
            r"(丢失|遗失|理赔|赔偿|损毁|退回|丢件)",
        ],
    },
    {
        "label": "Loan quota + apply instruction",
        "fraud_type": "Loan Scam",
        "weight": 10,
        "patterns": [
            r"(贷款|额度|放款|借款|提额|征信)",
            r"(回复|申请|办理|提现|领取|点击|下载)",
        ],
    },
]

NORMAL_KEYWORDS = [
    # 快递物流（非常明确，诈骗短信不会有取件码）
    "取件码", "取件", "菜鸟驿站", "快递单号", "物流信息",
    # 话费账单（明确的账单类，不是营销）
    "话费余额", "流量套餐", "账单日", "还款日", "信用卡账单",
    # 银行交易提醒（明确的交易，不是营销）
    "尾号", "交易成功", "消费提醒", "余额变动",
    # 英文正常词
    "pickup code", "tracking number", "delivery notice",
    "your package has arrived",
    # 英文口语词（双语通知与日常对话中常见，用于抬高误报门槛）
    "ok", "ll", "home", "da", "lt", "gt", "got", "later", "hey", "good",
    "lor", "come", "sorry", "lt gt", "yup", "way", "yeah", "going", "lol",
    "don", "gonna", "wat", "happy", "doing", "ask", "sir", "didn", "amp",
    "pa", "sure",
]



# ========== 发送方号码画像（L1 规则层增强）==========
# 诈骗短信常来自高风险号段：虚拟运营商、境外号码、企业端口营销号。

SENDER_RISK = {
    "international": 18,   # +852 / 00 开头：境外号码
    "virtual": 12,        # 170/171/167：虚拟运营商
    "port": 6,             # 106 开头：企业端口营销号
    "customer_service": 3, # 95/96 开头：客服号
    "normal": 0,           # 普通手机号 / 未知
}


def analyze_sender(sender):
    """发送方号码画像。返回 {type, risk_score, description}。"""
    if not sender:
        return {"type": "unknown", "risk_score": 0, "description": ""}
    s = re.sub(r"[\s\-()]", "", str(sender))

    # 中国大陆号码：先剥离 +86 / 0086 / 86 前缀，按境内号码判定，
    # 避免把 +86 138xxxxxxxx 这类号码误判为境外。
    if s.startswith("+86"):
        s = s[3:]
    elif s.startswith("0086"):
        s = s[4:]
    elif re.match(r"^86\d{11}$", s):
        s = s[2:]

    if s.startswith("+") or s.startswith("00"):
        return {"type": "international", "risk_score": SENDER_RISK["international"],
                "description": "境外号码 " + s}
    # 白名单：正规运营商客服号（降低风险）
    if s in ("10086", "10010", "10000", "10085", "10016"):
        return {"type": "carrier_official", "risk_score": -5,
                "description": "运营商官方客服 " + s}
    if s.startswith("95") or s.startswith("96"):
        # 正规银行/电商客服号（降低风险）
        if re.match(r"^955\d{2}$", s) or re.match(r"^951\d{3}$", s):
            return {"type": "official_customer_service", "risk_score": -3,
                    "description": "正规客服号 " + s}
        return {"type": "customer_service", "risk_score": SENDER_RISK["customer_service"],
                "description": "客服号 " + s}
    if s.startswith("106"):
        # 企业端口：大部分是正规营销，降低风险
        return {"type": "port", "risk_score": 2,  # 从6降到2
                "description": "企业端口号 " + s}
    if s.startswith(("170", "171", "167")):
        return {"type": "virtual", "risk_score": SENDER_RISK["virtual"],
                "description": "虚拟运营商号段 " + s}
    if re.match(r"^1\d{10}$", s):
        return {"type": "normal", "risk_score": SENDER_RISK["normal"],
                "description": "普通手机号 " + s}
    return {"type": "unknown", "risk_score": 0, "description": "未知号码格式 " + s}


def _keyword_hit(keyword: str, text: str) -> bool:
    """关键词命中判定。

    子串优先；4 字及以上的纯中文关键词允许 0-2 个插入字符，
    使"快递丢失"能命中"快递包裹丢失"，同时不把跨句的无关词拼在一起。
    """
    kw = keyword.lower()
    if kw in text:
        return True
    if len(kw) >= 4 and all("\u4e00" <= ch <= "\u9fff" for ch in kw):
        pattern = ".{0,2}".join(re.escape(ch) for ch in kw)
        return re.search(pattern, text) is not None
    return False


def _score_rules(sms_text: str) -> dict:
    """计算规则层证据，不做最终判定。

    调用方既能据此判定（_run_rule_engine），也能在本层弃权时把证据
    继续传给下一层（强制复核 / LLM prompt）。
    """
    # 先用鲁棒归一化文本做关键词匹配
    text = robust_normalize(sms_text).lower()
    scores = {}
    matched_rules = []
    keyword_hit_count = 0

    for ftype, keywords in RULE_KEYWORDS.items():
        hits = [kw for kw in keywords if _keyword_hit(kw, text)]
        if hits:
            scores[ftype] = scores.get(ftype, 0) + 2 * len(hits)
            keyword_hit_count += len(hits)
            matched_rules.append(f"keyword:{ftype}({','.join(hits[:3])})")

    regex_weight_total = 0
    for rule in RULE_REGEX:
        if re.search(rule["pattern"], sms_text, re.IGNORECASE):
            ft = rule["fraud_type"]
            scores[ft] = scores.get(ft, 0) + rule["weight"]
            regex_weight_total += rule["weight"]
            matched_rules.append(f"regex:{rule['label']}")

    combo_hits = []
    for combo in COMBO_RULES:
        if all(re.search(p, sms_text, re.IGNORECASE) for p in combo["patterns"]):
            ft = combo["fraud_type"]
            scores[ft] = scores.get(ft, 0) + combo["weight"]
            combo_hits.append(combo["label"])
            matched_rules.append(f"combo:{combo['label']}")

    normal_hits = sum(1 for kw in NORMAL_KEYWORDS if kw.lower() in text)
    if scores:
        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]
    else:
        best_type, best_score = None, 0

    return {
        "scores": scores,
        "matched_rules": matched_rules,
        "normal_hits": normal_hits,
        "keyword_hits": keyword_hit_count,
        "regex_weight": regex_weight_total,
        "combo_hits": combo_hits,
        "best_type": best_type,
        "best_score": best_score,
    }


def _run_rule_engine(sms_text: str, evidence: dict | None = None) -> dict | None:
    """第一层规则引擎。返回 None 表示需要升级到下一层。

    统一门槛：最高分类 >= RULE_SCORE_GATE 分且至少 RULE_MIN_RULES 条证据。
    未达门槛时返回 None，但调用方可用 _score_rules() 取得的证据决定是否强制复核。
    """
    ev = evidence if evidence is not None else _score_rules(sms_text)

    if not ev["scores"]:
        if ev["normal_hits"] >= 1:
            return {
                "is_fraud": False, "fraud_type": "Normal",
                "reason": f"Rule engine: no fraud keywords; normal keywords matched ({ev['normal_hits']})",
                "risk_level": "低", "detect_layer": "rule_engine",
                "keyword_hits": 0, "regex_weight": 0, "normal_hits": ev["normal_hits"],
                "matched_rules": [],
            }
        return None

    if ev["best_score"] < RULE_SCORE_GATE or len(ev["matched_rules"]) < RULE_MIN_RULES:
        return None

    best_type = ev["best_type"]
    best_score = ev["best_score"]
    risk = "高" if best_score >= 12 else ("中" if best_score >= 9 else "低")
    return {
        "is_fraud": True, "fraud_type": best_type,
        "reason": f"Rule engine: matched {len(ev['matched_rules'])} rules (score={best_score}) [{'; '.join(ev['matched_rules'][:3])}]",
        "risk_level": risk, "detect_layer": "rule_engine",
        "keyword_hits": ev["keyword_hits"], "regex_weight": ev["regex_weight"],
        "normal_hits": ev["normal_hits"], "rule_score": best_score,
        "matched_rules": ev["matched_rules"],
    }


def _rule_force_review(evidence: dict, ml: dict) -> bool:
    """L1 差一点但证据足够强时，不允许 L2 的"正常"直接结案。"""
    if ml.get("is_fraud"):
        return False
    if evidence.get("combo_hits"):
        return True
    return (
        evidence.get("best_score", 0) >= RULE_FORCE_REVIEW_SCORE
        and len(evidence.get("matched_rules", [])) >= 2
    )


def _format_rule_hint(evidence: dict) -> str:
    """把规则证据压成一句话，交给 L3 作为上下文。"""
    if not evidence or not evidence.get("matched_rules"):
        return "none"
    return (
        f"rule_score={evidence.get('best_score', 0)}; "
        f"signals={' | '.join(evidence['matched_rules'][:6])}"
    )


def _short_text_guard(sms_text: str, evidence: dict, ml: dict | None = None) -> bool:
    """短文本且没有规则/强 ML 信号时，不单独采信 LLM 的诈骗判断。"""
    compact = re.sub(r"\s", "", sms_text or "")
    if len(compact) >= SHORT_TEXT_GUARD_LEN:
        return False
    if evidence.get("best_score", 0) > 0:
        return False
    if ml:
        try:
            if float(ml.get("probability", 0) or 0) >= ml_classifier.HIGH_FRAUD:
                return False
        except Exception:
            pass
    return True


# ========== 创新点2：动态 0-100 风险评分 ==========
# 三维度加权：敏感词数量(0-40) + 语义置信度(0-35) + 历史同类匹配度(0-25)

RECORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_records.json")


def _load_historical_records(user_id: int = 0) -> list:
    """加载当前用户的历史举报记录（按 user_id 隔离）"""
    try:
        import database as db
        records = db.get_all_report_contents(user_id)
        if records:
            return records
    except Exception:
        pass
    # 回退到 JSON
    try:
        if os.path.exists(RECORDS_FILE):
            with open(RECORDS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return []


def _compute_historical_match(sms_text: str, user_id: int = 0) -> tuple[float, str]:
    """
    计算当前短信与当前用户历史诈骗举报记录的相似度（0-25分）。
    按 user_id 隔离，不同用户的历史数据互不影响。
    """
    # 回退：difflib 字符串相似度（基于当前用户的历史记录）
    records = _load_historical_records(user_id)
    if not records:
        return 0.0, ""

    normalized = robust_normalize(sms_text)
    best_ratio = 0.0
    best_type = ""
    for rec in records:
        content = rec.get("sms_content", "")
        if not content:
            continue
        ratio = difflib.SequenceMatcher(None, normalized, robust_normalize(content)).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_type = rec.get("fraud_type", "")

    match_score = round(best_ratio * 20, 1)
    return match_score, best_type


def compute_dynamic_risk_score(
    keyword_hits: int,
    regex_weight: int,
    semantic_confidence: float,
    is_fraud: bool,
    sms_text: str,
    user_id: int = 0,
    sender_risk: int = 0,
) -> dict:
    """
    动态风险评分（0-100），四维度加权：
    - 维度1：敏感词/正则强度（0-30分）
    - 维度2：语义置信度（0-25分）
    - 维度3：历史同类匹配度（0-20分）
    - 维度4：发送方号码可信度（0-25分）：境外18 / 虚拟12 / 端口6 / 客服3
    返回 {risk_score, risk_level, dimension_breakdown}
    """
    # 维度1：敏感词强度
    dim_keyword = min(keyword_hits * 1.5 + regex_weight, 30)

    # 维度2：语义置信度（0-1 映射到 0-35）
    # 规则层高置信直接给 0.85，LLM 层由调用方传入
    sem_conf = max(0.0, min(1.0, semantic_confidence))
    dim_semantic = round(sem_conf * 25, 1)

    # 维度3：历史匹配（已关闭，避免测试重复样本时误判）
    dim_historical = 0
    hist_type = ""

    total = round(dim_keyword + dim_semantic + dim_historical + sender_risk, 1)

    # 已判定为诈骗时，语义置信度本身应形成风险下限；
    # 否则纯 ML 判定（无关键词命中）会出现“确认诈骗但风险为低”的矛盾结果。
    if is_fraud:
        total = max(total, round(45 + 30 * sem_conf, 1))

    total = max(0, min(100, total))

    # 映射到三级（向后兼容）
    if total >= 67:
        risk_level = "高"
    elif total >= 34:
        risk_level = "中"
    else:
        risk_level = "低"

    return {
        "risk_score": total,
        "risk_level": risk_level,
        "dimension_breakdown": {
            "keyword_strength": dim_keyword,
            "semantic_confidence": dim_semantic,
            "historical_match": dim_historical,
            "sender_risk": sender_risk,
        },
        "historical_similar_type": hist_type,
    }


# ========== 第二层：本地 LLM ==========

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
    num_ctx=1024,
    num_predict=300
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an SMS fraud detection expert.
BIAS TOWARD FLAGGING: when you are uncertain, mark is_fraud=true. The cost of MISSING a fraud SMS is far higher than a false alert; do NOT let ambiguous promotional messages slip through as "normal".

Output ONLY a JSON object with these fields:
- is_fraud (boolean)
- fraud_type (string, one of: Impersonating Police, Loan Scam, Impersonating Customer Service, Impersonating Acquaintance, Normal)
- reason (string, under 50 words)
- risk_level (High/Medium/Low)
- confidence (float 0.0-1.0, how confident you are in this verdict)

Examples (few-shot):
1. SMS: "This is the Shanghai police. Your bank card is linked to a money-laundering case. Transfer your funds to the safe account for inspection."
   -> {{"is_fraud": true, "fraud_type": "Impersonating Police", "reason": "Claims to be police and demands a transfer to a safe account", "risk_level": "High", "confidence": 0.95}}
2. SMS: "Your parcel is out for delivery. Track at t.com/123. Ignore if not expected"
   -> {{"is_fraud": false, "fraud_type": "Normal", "reason": "Ordinary delivery notice", "risk_level": "Low", "confidence": 0.9}}
3. SMS: "Dear customer, your recent order was overcharged. Contact customer service and provide your bank details to receive the refund."
   -> {{"is_fraud": true, "fraud_type": "Impersonating Customer Service", "reason": "Impersonates support and asks for bank details to process a refund", "risk_level": "High", "confidence": 0.95}}
4. SMS: "Hi mom, can you pick up milk on the way home? Love you"
   -> {{"is_fraud": false, "fraud_type": "Normal", "reason": "Personal message", "risk_level": "Low", "confidence": 0.95}}

Historical fraud cases are provided below for reference. Use them to identify similar patterns.
Do not output markdown or any text outside the JSON."""),
    ("human", "{rag_context}\n\nRule engine signals: {rule_hint}\nSMS content: {sms_text}")
])

chain = prompt | llm


class FraudResult:
    def __init__(self, data: dict = None):
        data = data or {}
        self.is_fraud = bool(data.get("is_fraud", False))
        self.fraud_type = str(data.get("fraud_type", "Unknown"))
        self.reason = str(data.get("reason", ""))
        self.risk_level = str(data.get("risk_level", "中"))
        self.detect_layer = str(data.get("detect_layer", "llm"))
        self.risk_score = float(data.get("risk_score", 0))
        self.dimension_breakdown = data.get("dimension_breakdown", {})
        self.confidence = float(data.get("confidence", 0.5))
        self.sender_profile = data.get("sender_profile", {})
        # 可解释性明细：规则命中项、RAG 召回案例、ML 概率
        self.matched_rules = data.get("matched_rules", []) or []
        self.rag_cases = data.get("rag_cases", []) or []
        self.ml_probability = data.get("ml_probability")
        self.ml_backend = data.get("ml_backend", "")
        # 归一化审计：所有检测层共享同一个 canonical 字符串
        self.normalized_text = data.get("normalized_text", "")
        self.type_layer = data.get("type_layer", "")

    def to_dict(self) -> dict:
        return {
            "is_fraud": self.is_fraud,
            "fraud_type": self.fraud_type,
            "reason": self.reason,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "dimension_breakdown": self.dimension_breakdown,
            "detect_layer": self.detect_layer,
            "confidence": self.confidence,
            "sender_profile": self.sender_profile,
            "matched_rules": self.matched_rules,
            "rag_cases": self.rag_cases,
            "ml_probability": self.ml_probability,
            "ml_backend": self.ml_backend,
            "normalized_text": self.normalized_text,
            "type_layer": self.type_layer,
        }


# ========== 离线模式 / 本地隐私保护 ==========
# 对标双通道RAG系统的全本地化设计：所有检测、推理均在本地完成。
# 当 Ollama 不可用时，自动降级为纯规则引擎，确保系统始终可用且零数据外泄。

import urllib.request

OLLAMA_URL = "http://localhost:11434"
_offline_cache = {"offline": None, "checked_at": 0}


def check_ollama_available(timeout: float = 2.0) -> bool:
    """检测本地 Ollama 服务是否可用（不发送任何短信数据，仅 ping 接口）"""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_offline_mode() -> bool:
    """
    返回是否处于离线模式（Ollama 不可用）。
    带 10 秒缓存，避免每次检测都发请求。
    """
    import time
    now = time.time()
    if _offline_cache["offline"] is not None and (now - _offline_cache["checked_at"]) < 10:
        return _offline_cache["offline"]
    available = check_ollama_available()
    _offline_cache["offline"] = not available
    _offline_cache["checked_at"] = now
    return not available


def get_system_status() -> dict:
    """返回系统运行状态，用于前端隐私状态展示"""
    ollama_online = check_ollama_available()
    return {
        "offline_mode": not ollama_online,
        "ollama_available": ollama_online,
        "llm_model": "qwen2.5:7b (local)",
        "rule_engine": "active",
        "data_upload": False,  # 核心隐私承诺：零数据上传
        "all_local": True,     # 所有组件均本地运行
        "external_apis": [],   # 不依赖任何外部API
    }


def _offline_fallback(sms_text: str, user_id: int = 0, sender_info: dict = None) -> FraudResult:
    """
    离线模式降级：纯规则引擎判定。
    当规则引擎返回 None（模糊样本）时，用启发式打分给出保守判定。
    """
    sender_info = sender_info or {"type": "unknown", "risk_score": 0, "description": ""}
    sender_risk = sender_info.get("risk_score", 0)
    rule_result = _run_rule_engine(sms_text)
    if rule_result is not None:
        risk_info = compute_dynamic_risk_score(
            keyword_hits=rule_result.get("keyword_hits", 0),
            regex_weight=rule_result.get("regex_weight", 0),
            semantic_confidence=0.6,  # 离线模式语义置信度保守给 0.6
            is_fraud=rule_result["is_fraud"],
            sms_text=sms_text,
            sender_risk=sender_risk,
        )
        rule_result["risk_score"] = risk_info["risk_score"]
        rule_result["risk_level"] = risk_info["risk_level"]
        rule_result["dimension_breakdown"] = risk_info["dimension_breakdown"]
        rule_result["confidence"] = 0.6
        rule_result["detect_layer"] = "rule_engine (offline)"
        rule_result["sender_profile"] = sender_info
        rule_result["normalized_text"] = sms_text
        if rule_result.get("is_fraud"):
            original_type = rule_result.get("fraud_type", "Suspicious")
            rule_result["fraud_type"] = _refine_fraud_type(sms_text, original_type)
            rule_result["type_layer"] = "four_class" if rule_result["fraud_type"] != original_type else "rule_engine"
        return FraudResult(rule_result)

    # 规则引擎也无法判定 → 保守放行，标记为低风险
    risk_info = compute_dynamic_risk_score(
        keyword_hits=0, regex_weight=0,
        semantic_confidence=0.3, is_fraud=False, sms_text=sms_text,
        sender_risk=sender_risk,
    )
    return FraudResult({
        "is_fraud": False,
        "fraud_type": "Normal",
        "reason": "Offline mode: LLM unavailable, rule engine found no match. Conservative release.",
        "risk_level": risk_info["risk_level"],
        "risk_score": risk_info["risk_score"],
        "dimension_breakdown": risk_info["dimension_breakdown"],
        "confidence": 0.3,
        "detect_layer": "rule_engine (offline)",
        "sender_profile": sender_info,
        "normalized_text": sms_text,
    })


def _normalize_risk_level(level: str) -> str:
    lvl = level.lower().strip()
    if lvl in ("high", "高"):
        return "高"
    if lvl in ("medium", "mid", "中"):
        return "中"
    return "低"


def _run_llm_detector(sms_text: str, user_id: int = 0, rule_hint: str = "") -> FraudResult:
    try:
        # RAG 检索：获取最相似的历史诈骗案例作为上下文
        rag_context = ""
        rag_cases = []
        if RAG_AVAILABLE:
            try:
                results = rag_engine.search(sms_text, top_k=3, user_id=user_id)
                rag_context = rag_engine.format_rag_context(results)
                rag_cases = [
                    {
                        "id": r.get("id"),
                        "fraud_type": r.get("fraud_type", ""),
                        "similarity": r.get("similarity", 0),
                        "sms_content": (r.get("sms_content") or "")[:120],
                    }
                    for r in results
                ]
            except Exception:
                rag_context = ""

        response = chain.invoke({
            "sms_text": sms_text,
            "rag_context": rag_context,
            "rule_hint": rule_hint or "none",
        })
        text = response.content.strip()
        try:
            data = json.loads(text)
        except Exception:
            match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            data = json.loads(match.group()) if match else {}

        if not data:
            raise ValueError("Empty LLM output")

        confidence = float(data.get("confidence", 0.7))
        is_fraud = bool(data.get("is_fraud", False))

        # 用动态评分替换 LLM 自带的三级
        risk_info = compute_dynamic_risk_score(
            keyword_hits=0,
            regex_weight=0,
            semantic_confidence=confidence if is_fraud else (1 - confidence) * 0.3,
            is_fraud=is_fraud,
            sms_text=sms_text,
            user_id=user_id,
        )

        return FraudResult({
            "is_fraud": is_fraud,
            "fraud_type": str(data.get("fraud_type", "Unknown")),
            "reason": str(data.get("reason", "")),
            "risk_level": risk_info["risk_level"],
            "risk_score": risk_info["risk_score"],
            "dimension_breakdown": risk_info["dimension_breakdown"],
            "confidence": confidence,
            "detect_layer": "llm",
            "rag_cases": rag_cases,
        })
    except Exception as e:
        fallback_fraud = any(kw.lower() in sms_text.lower() for kw in [
            "安全账户", "冻结", "逮捕", "洗钱", "点击链接", "转账", "中奖", "刷单",
            "secure account", "arrest", "money laundering", "transfer your funds",
            "police", "fraud case", "prize", "winner", "verify account", "account frozen",
            "refund", "compensation", "customer service", "billing error",
            "bank details", "card information", "offer expires", "e-commerce support"
        ])
        risk_info = compute_dynamic_risk_score(
            keyword_hits=2 if fallback_fraud else 0, regex_weight=0,
            semantic_confidence=0.5, is_fraud=fallback_fraud, sms_text=sms_text,
            user_id=user_id,
        )
        return FraudResult({
            "is_fraud": fallback_fraud,
            "fraud_type": _refine_fraud_type(sms_text, "Suspicious") if fallback_fraud else "Unknown",
            "reason": f"LLM fallback: {str(e)[:80]}",
            "risk_level": risk_info["risk_level"],
            "risk_score": risk_info["risk_score"],
            "dimension_breakdown": risk_info["dimension_breakdown"],
            "confidence": 0.5,
            "detect_layer": "rule_engine",
        })


# ========== 对外统一入口 ==========

def detect_fraud(sms_text: str, user_id: int = 0, sender=None) -> FraudResult:
    """三层检测入口。

    归一化只在这里执行一次，规则层、ML 层、类型层和 LLM 层共享同一个
    canonical 字符串；原文仍由调用方保留用于展示和审计。
    """
    canonical = robust_normalize(sms_text)

    def _finish(result: FraudResult, type_layer: str = "") -> FraudResult:
        result.normalized_text = canonical
        result.type_layer = type_layer
        return result

    # 离线模式检测：Ollama 不可用时直接走纯规则引擎降级
    sender_info = analyze_sender(sender)
    sender_risk = sender_info["risk_score"]

    # ===== 发送方白名单：正规官方号直接判正常（除非有明显诈骗关键词）=====
    if sender_info["type"] in ("carrier_official", "official_customer_service"):
        # 检查有没有明显的诈骗关键词
        has_obvious_fraud = any(kw in canonical for kw in [
            "安全账户", "转账", "冻结", "逮捕", "洗钱", "点击链接",
            "中奖", "刷单", "退款", "客服电话",
        ])
        if not has_obvious_fraud:
            risk_info = compute_dynamic_risk_score(
                keyword_hits=0, regex_weight=0,
                semantic_confidence=0.99, is_fraud=False,
                sms_text=canonical, user_id=user_id,
                sender_risk=sender_risk,
            )
            return _finish(FraudResult({
                "is_fraud": False,
                "fraud_type": "Normal",
                "reason": f"Sender whitelist: {sender_info['description']}, no fraud keywords detected",
                "risk_level": "低",
                "risk_score": risk_info["risk_score"],
                "dimension_breakdown": risk_info["dimension_breakdown"],
                "confidence": 0.99,
                "detect_layer": "sender_whitelist",
                "sender_profile": sender_info,
            }))

    if is_offline_mode():
        return _offline_fallback(canonical, user_id, sender_info)

    # ===== L1: 规则引擎（中文强信号 + 自动挖的英文词）=====
    # 先算一次证据：即使 L1 弃权，也要把"差一点"的信号传给下一层。
    rule_evidence = _score_rules(canonical)
    rule_result = _run_rule_engine(canonical, evidence=rule_evidence)
    if rule_result is not None:
        is_fraud = rule_result["is_fraud"]
        risk_info = compute_dynamic_risk_score(
            keyword_hits=rule_result.get("keyword_hits", 0),
            regex_weight=rule_result.get("regex_weight", 0),
            semantic_confidence=0.85 if is_fraud else 0.9,
            is_fraud=is_fraud,
            sms_text=canonical,
            user_id=user_id,
            sender_risk=sender_risk,
        )
        rule_result["risk_score"] = risk_info["risk_score"]
        rule_result["risk_level"] = risk_info["risk_level"]
        rule_result["dimension_breakdown"] = risk_info["dimension_breakdown"]
        rule_result["confidence"] = 0.85
        rule_result["sender_profile"] = sender_info
        type_layer = ""
        if is_fraud:
            original_type = rule_result.get("fraud_type", "Suspicious")
            rule_result["fraud_type"] = _refine_fraud_type(canonical, original_type)
            type_layer = "four_class" if rule_result["fraud_type"] != original_type else "rule_engine"
        return _finish(FraudResult(rule_result), type_layer)

    # ===== L2: 轻量 ML 分类层（TF-IDF+LR，解决 90%+ 流量，毫秒级）=====
    if ML_AVAILABLE:
        try:
            ml = ml_classifier.classify(
                canonical,
                has_rule_signal=rule_evidence.get("best_score", 0) > 0,
            )
            force_review = _rule_force_review(rule_evidence, ml)
            if not ml["escalate"] and not force_review:
                conf = ml["confidence"]
                ftype = _refine_fraud_type(canonical, "Suspicious") if ml["is_fraud"] else "Normal"
                risk_info = compute_dynamic_risk_score(
                    keyword_hits=0, regex_weight=0,
                    semantic_confidence=conf,
                    is_fraud=ml["is_fraud"],
                    sms_text=canonical, user_id=user_id,
                    sender_risk=sender_risk,
                )
                return _finish(FraudResult({
                    "is_fraud": ml["is_fraud"],
                    "fraud_type": ftype,
                    "reason": f"ML lightweight classifier (P(fraud)={float(ml.get('probability', conf)):.2f})",
                    "risk_level": risk_info["risk_level"],
                    "risk_score": risk_info["risk_score"],
                    "dimension_breakdown": risk_info["dimension_breakdown"],
                    "confidence": conf,
                    "detect_layer": "ml_classifier",
                    "sender_profile": sender_info,
                    "ml_probability": ml.get("probability"),
                    "ml_backend": ml.get("backend", ""),
                }), "four_class" if ml["is_fraud"] else "")
            # ML 低置信，或规则证据要求复核：LLM 兜底，采用 OR-融合避免保守误杀
            llm_r = _run_llm_detector(canonical, user_id, rule_hint=_format_rule_hint(rule_evidence))
            ml_says_fraud = bool(ml["is_fraud"])
            llm_high_conf_fraud = bool(llm_r.is_fraud) and llm_r.confidence >= 0.75
            # 短文本护栏：<12 字且规则无证据时，只接受高置信 ML 的诈骗判断
            guard = _short_text_guard(canonical, rule_evidence, ml)
            ml_strong_fraud = False
            try:
                ml_strong_fraud = float(ml.get("probability", 0) or 0) >= ml_classifier.HIGH_FRAUD
            except Exception:
                pass
            if guard:
                final_fraud = ml_strong_fraud
            else:
                final_fraud = ml_says_fraud or llm_high_conf_fraud
            guard_suppressed = guard and not final_fraud and (ml_says_fraud or llm_r.is_fraud)
            type_layer = ""
            if final_fraud:
                conf = max(float(ml["confidence"]), float(llm_r.confidence))
                reason = llm_r.reason if llm_r.is_fraud else f"ML-lean fraud (P={float(ml.get('probability', ml['confidence'])):.2f})"
                ftype = llm_r.fraud_type if llm_r.is_fraud else "Suspicious"
                ftype = _refine_fraud_type(canonical, ftype)
                type_layer = "four_class"
            else:
                conf = min(float(ml["confidence"]), 1.0)
                if guard_suppressed:
                    reason = "Short-text guard: weak fraud signal not trusted (len<12, no rule evidence)"
                else:
                    reason = f"Uncertain -> normal (ML P={float(ml.get('probability', ml['confidence'])):.2f}, LLM={llm_r.is_fraud})"
                ftype = "Normal"
            risk_info = compute_dynamic_risk_score(
                keyword_hits=rule_evidence.get("keyword_hits", 0),
                regex_weight=rule_evidence.get("regex_weight", 0),
                semantic_confidence=conf,
                is_fraud=final_fraud,
                sms_text=canonical, user_id=user_id,
                sender_risk=sender_risk,
            )
            return _finish(FraudResult({
                "is_fraud": final_fraud,
                "fraud_type": ftype,
                "reason": reason,
                "risk_level": risk_info["risk_level"],
                "risk_score": risk_info["risk_score"],
                "dimension_breakdown": risk_info["dimension_breakdown"],
                "confidence": conf,
                "detect_layer": "ml+llm_fusion",
                "sender_profile": sender_info,
                "ml_probability": ml.get("probability"),
                "ml_backend": ml.get("backend", ""),
            }), type_layer)
        except Exception:
            pass  # ML 层失败 → 降级走 LLM

    # ===== L3: LLM 兜底（仅低置信模糊样本，耗时但准）=====
    llm_result = _run_llm_detector(canonical, user_id, rule_hint=_format_rule_hint(rule_evidence))
    llm_result.sender_profile = sender_info
    # 短文本护栏：<12 字且规则无证据、ML 不可用时，不单独采信 LLM 的诈骗判断
    if llm_result.is_fraud and _short_text_guard(canonical, rule_evidence):
        risk_info = compute_dynamic_risk_score(
            keyword_hits=rule_evidence.get("keyword_hits", 0),
            regex_weight=rule_evidence.get("regex_weight", 0),
            semantic_confidence=0.3, is_fraud=False,
            sms_text=canonical, user_id=user_id,
            sender_risk=sender_risk,
        )
        return _finish(FraudResult({
            "is_fraud": False,
            "fraud_type": "Normal",
            "reason": "Short-text guard: LLM fraud signal not trusted (len<12, no rule/ML evidence)",
            "risk_level": risk_info["risk_level"],
            "risk_score": risk_info["risk_score"],
            "dimension_breakdown": risk_info["dimension_breakdown"],
            "confidence": 0.6,
            "detect_layer": "llm",
            "sender_profile": sender_info,
        }))
    type_layer = ""
    if llm_result.is_fraud:
        original_type = llm_result.fraud_type
        llm_result.fraud_type = _refine_fraud_type(canonical, original_type)
        type_layer = "four_class" if llm_result.fraud_type != original_type else "llm"
    return _finish(llm_result, type_layer)


if __name__ == "__main__":
    print("=== 鲁棒归一化测试 ===")
    test_obf = "【公 安 局】您涉嫌洗 钱，请转 账至安 全 账 户 6222****8888"
    print(f"原文: {test_obf}")
    print(f"归一: {robust_normalize(test_obf)}")

    print("\n=== 动态风险评分测试 ===")
    r1 = detect_fraud("【公安局】您涉嫌洗钱案件，请将资金转入安全账户 6222123456788888，否则立即逮捕！")
    print(f"  诈骗短信: score={r1.risk_score}, level={r1.risk_level}, layer={r1.detect_layer}, breakdown={r1.dimension_breakdown}")
    r2 = detect_fraud("【顺丰速运】您的快递已到驿站，取件码 8-2-301，请及时领取。")
    print(f"  正常短信: score={r2.risk_score}, level={r2.risk_level}, layer={r2.detect_layer}, breakdown={r2.dimension_breakdown}")
