# tests/test_robust_normalize.py
# 鲁棒文本归一化单元测试
from fraud_detector import robust_normalize


class TestRobustNormalize:
    def test_full_width_digits(self):
        """全角数字应转为半角"""
        assert robust_normalize("１２３４５") == "12345"

    def test_full_width_letters(self):
        """全角字母应转为半角"""
        assert robust_normalize("ＡＢＣ") == "ABC"

    def test_full_width_punctuation(self):
        """全角括号按 NFKC 转半角；【】属于独立正字法，不做折叠"""
        assert robust_normalize("（）【】") == "()【】"

    def test_split_keyword_secure_account(self):
        """被拆字的'安全账户'应还原"""
        assert "安全账户" in robust_normalize("安 全 账 户")

    def test_split_keyword_transfer(self):
        """被拆字的'转账'应还原"""
        assert "转账" in robust_normalize("转.账")

    def test_split_keyword_arrest(self):
        """被拆字的'逮捕'应还原"""
        assert "逮捕" in robust_normalize("逮-捕")

    def test_whitespace_compression(self):
        """多余空白应压缩"""
        assert robust_normalize("hello    world") == "hello world"

    def test_full_width_space(self):
        """全角空格应转为普通空格"""
        assert "\u3000" not in robust_normalize("hello\u3000world")

    def test_empty_string(self):
        """空字符串应返回空"""
        assert robust_normalize("") == ""

    def test_none_handling(self):
        """None 应返回空字符串"""
        assert robust_normalize(None) == ""

    def test_mixed_obfuscation(self):
        """混合混淆应全部还原"""
        text = "【公 安 局】您涉嫌洗 钱，请转 账至安 全 账 户"
        normalized = robust_normalize(text)
        assert "洗钱" in normalized
        assert "转账" in normalized
        assert "安全账户" in normalized

    def test_preserves_normal_text(self):
        """正常文本不应被改变"""
        assert robust_normalize("Hello World 123") == "Hello World 123"
