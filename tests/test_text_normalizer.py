# tests/test_text_normalizer.py
# 归一化器单元测试：每一类变换一组「输入 → 期望输出」，并检查幂等性。
import pytest

from text_normalizer import (
    canonicalize,
    canonicalize_with_ops,
    find_any_url,
    find_scheme_less_domains,
)


class TestCanonicalize:
    def test_nfkc_fullwidth(self):
        assert canonicalize("１２３４５ ＡＢＣ") == "12345 ABC"

    def test_nfkc_kangxi_radicals(self):
        assert canonicalize("⼀⼈⼝") == "一人口"

    def test_nfkc_math_alphanumerics(self):
        assert canonicalize("𝐀𝐁𝐂 𝟏𝟐𝟑") == "ABC 123"

    def test_format_characters_removed(self):
        assert canonicalize("转\u200b账\u200c到\u200d安全\ufeff账户") == "转账到安全账户"

    def test_soft_hyphen_removed(self):
        assert canonicalize("银\u00ad行卡") == "银行卡"

    def test_emoji_removed(self):
        assert canonicalize("恭喜中奖😊请点击链接🎉") == "恭喜中奖请点击链接"

    def test_confusable_fold(self):
        # 西里尔字母 а р у 分别折叠为 a p y
        assert canonicalize("раураl") == "paypal"

    def test_traditional_to_simplified(self):
        assert canonicalize("轉賬到安全賬戶") == "转账到安全账户"

    def test_split_keyword_space(self):
        # 关键词内部的分隔符被消掉，关键词之间的普通空格保留
        assert canonicalize("请 转 账 到 安 全 账 户") == "请 转账 到 安全账户"

    def test_split_keyword_mixed_separators(self):
        assert canonicalize("安.全-账_户") == "安全账户"

    def test_longest_term_priority(self):
        # 「安全账户」应先于「账户」被还原
        assert canonicalize("安 全 账 户") == "安全账户"

    def test_space_guard_keeps_unrelated_spaces(self):
        # 守卫词典之外的空格不会被合并
        assert canonicalize("今 天 天 气 不 错") == "今 天 天 气 不 错"

    def test_whitespace_collapse(self):
        assert canonicalize("hello    world\u3000\u3000again") == "hello world again"

    def test_empty_and_none(self):
        assert canonicalize("") == ""
        assert canonicalize(None) == ""

    def test_idempotent(self):
        samples = [
            "【公 安 局】您涉嫌洗 钱，请转 账至安 全 账 户",
            "恭喜中奖😊请点击链接 t.cn/AbC123",
            "轉賬到安全賬戶",
            "𝐀𝐁𝐂 １２３",
        ]
        for sample in samples:
            once = canonicalize(sample)
            assert canonicalize(once) == once

    def test_ops_reported(self):
        _, ops = canonicalize_with_ops("１２３\u200b")
        assert "nfkc" in ops
        assert "strip_format_and_symbols" in ops

    def test_ops_empty_when_clean(self):
        text, ops = canonicalize_with_ops("hello world 123")
        assert text == "hello world 123"
        assert ops == []


class TestUrlExtraction:
    def test_ideographic_dot_domain(self):
        assert canonicalize("访问 t。cn/AbC123") == "访问 t.cn/AbC123"

    def test_ideographic_dot_sentence_untouched(self):
        assert canonicalize("我们明天见。请带伞。") == "我们明天见。请带伞。"

    def test_scheme_less_domains(self):
        found = find_scheme_less_domains("请访问 t.cn/AbC123 或 bad.xyz/x，价格1.5元")
        assert found == ["t.cn/AbC123", "bad.xyz/x"]

    def test_no_false_positive_on_decimal(self):
        assert find_scheme_less_domains("余额 1.5 元，折扣 8.8 折") == []

    def test_no_false_positive_on_email(self):
        assert find_scheme_less_domains("发到 user@mail.com") == []

    def test_scheme_urls(self):
        urls = find_any_url("点击 https://a.cn/x 或 hxxp://b.top/y 查看")
        assert "https://a.cn/x" in urls
        assert "hxxp://b.top/y" in urls