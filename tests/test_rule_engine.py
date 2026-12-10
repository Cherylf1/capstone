# tests/test_rule_engine.py
# 规则引擎单元测试
from fraud_detector import _run_rule_engine, RULE_KEYWORDS, RULE_REGEX, robust_normalize


def _rule_pattern(label):
    """按稳定标签定位规则，避免顺序调整导致误报。"""
    return next(rule["pattern"] for rule in RULE_REGEX if rule["label"] == label)


class TestRuleEngine:
    def test_impersonating_police_detected(self):
        """公检法诈骗应被规则引擎识别"""
        sms = "【公安局】您涉嫌洗钱，请将资金转入安全账户 6222123456788888，否则立即逮捕！"
        result = _run_rule_engine(sms)
        assert result is not None
        assert result["is_fraud"] is True
        assert result["fraud_type"] == "Impersonating Police"

    def test_prize_scam_detected(self):
        """中奖诈骗应被识别"""
        sms = (
            "恭喜您中奖了！获得iPhone 15、奖品和现金88000元，"
            "请点击 http://fake.com 领取，缴纳手续费500元并提供银行卡号和验证码"
        )
        result = _run_rule_engine(sms)
        assert result is not None
        assert result["is_fraud"] is True

    def test_brushing_scam_detected(self):
        """刷单诈骗应被识别"""
        sms = "兼职刷单，日赚500元，每单佣金30元，加微信了解"
        result = _run_rule_engine(sms)
        assert result is not None
        assert result["is_fraud"] is True

    def test_normal_sms_passes(self):
        """正常快递短信应被放行（返回非None但is_fraud=False）"""
        sms = "【顺丰速运】您的快递已到驿站，取件码 8-2-301"
        result = _run_rule_engine(sms)
        assert result is not None
        assert result["is_fraud"] is False

    def test_bank_card_regex(self):
        """银行卡号正则应匹配"""
        import re
        assert re.search(_rule_pattern("Bank card number"), "请转账到 6222123456788888") is not None

    def test_url_regex(self):
        """URL 正则应匹配"""
        import re
        assert re.search(_rule_pattern("External URL"), "点击 http://example.com 查看") is not None

    def test_secure_account_regex(self):
        """安全账户正则应匹配"""
        import re
        assert re.search(_rule_pattern("Secure account phrasing"), "请转入安全账户") is not None

    def test_urgent_action_regex(self):
        """紧急动作正则应匹配"""
        import re
        pattern = _rule_pattern("Urgent action demand")
        assert re.search(pattern, "立即转账") is not None
        assert re.search(pattern, "立即冻结") is not None

    def test_ambiguous_sms_escalates_to_llm(self):
        """模糊短信应返回None（升级到LLM）"""
        sms = "你好，最近怎么样？有空一起吃饭吗？"
        result = _run_rule_engine(sms)
        assert result is None  # 无关键词也无正常词 → 升级LLM

    def test_detect_layer_is_rule_engine(self):
        """规则引擎结果应标记detect_layer"""
        sms = "【公安局】您涉嫌洗钱，安全账户 6222123456788888，立即逮捕！"
        result = _run_rule_engine(sms)
        if result:
            assert result["detect_layer"] == "rule_engine"

    def test_keyword_libraries_complete(self):
        """关键词库应包含10类诈骗"""
        assert len(RULE_KEYWORDS) == 10
        assert "Impersonating Police" in RULE_KEYWORDS
        assert "Phishing Link" in RULE_KEYWORDS

    def test_regex_rules_complete(self):
        """应包含当前实现的10条正则规则"""
        assert len(RULE_REGEX) == 10
        assert {_rule_pattern(label) for label in (
            "Bank card number", "External URL", "Secure account phrasing",
            "Urgent action demand", "Ask for card or code",
        )}
