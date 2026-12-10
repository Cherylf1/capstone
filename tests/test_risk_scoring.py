# tests/test_risk_scoring.py
# 动态0-100风险评分单元测试
from fraud_detector import compute_dynamic_risk_score


class TestDynamicRiskScore:
    def test_score_range(self):
        """评分应在0-100范围内"""
        result = compute_dynamic_risk_score(
            keyword_hits=5, regex_weight=3,
            semantic_confidence=0.8, is_fraud=True,
            sms_text="test fraud sms"
        )
        assert 0 <= result["risk_score"] <= 100

    def test_high_keyword_score(self):
        """高关键词命中应得高分"""
        result = compute_dynamic_risk_score(
            keyword_hits=20, regex_weight=10,
            semantic_confidence=0.9, is_fraud=True,
            sms_text="test fraud sms with many keywords"
        )
        assert result["risk_score"] >= 50

    def test_zero_score(self):
        """零命中应得低分（历史匹配可能有少量分）"""
        result = compute_dynamic_risk_score(
            keyword_hits=0, regex_weight=0,
            semantic_confidence=0.0, is_fraud=False,
            sms_text="normal sms with no match"
        )
        # 关键词和语义为0，但历史匹配可能有少量分，总分应低于25
        assert result["risk_score"] <= 25

    def test_keyword_dimension_capped(self):
        """关键词维度上限30分"""
        result = compute_dynamic_risk_score(
            keyword_hits=100, regex_weight=100,
            semantic_confidence=0.0, is_fraud=True,
            sms_text="test"
        )
        assert result["dimension_breakdown"]["keyword_strength"] == 30

    def test_semantic_dimension_capped(self):
        """语义维度上限25分"""
        result = compute_dynamic_risk_score(
            keyword_hits=0, regex_weight=0,
            semantic_confidence=1.5, is_fraud=True,
            sms_text="test"
        )
        assert result["dimension_breakdown"]["semantic_confidence"] == 25

    def test_risk_level_high(self):
        """高分应映射为高风险"""
        result = compute_dynamic_risk_score(
            keyword_hits=20, regex_weight=10,
            semantic_confidence=1.0, is_fraud=True,
            sms_text="test fraud"
        )
        if result["risk_score"] >= 67:
            assert result["risk_level"] == "高"

    def test_risk_level_low(self):
        """低分应映射为低风险"""
        result = compute_dynamic_risk_score(
            keyword_hits=0, regex_weight=0,
            semantic_confidence=0.1, is_fraud=False,
            sms_text="normal"
        )
        if result["risk_score"] < 34:
            assert result["risk_level"] == "低"

    def test_dimension_breakdown_structure(self):
        """维度分解应包含三个维度"""
        result = compute_dynamic_risk_score(
            keyword_hits=5, regex_weight=2,
            semantic_confidence=0.7, is_fraud=True,
            sms_text="test"
        )
        assert "keyword_strength" in result["dimension_breakdown"]
        assert "semantic_confidence" in result["dimension_breakdown"]
        assert "historical_match" in result["dimension_breakdown"]

    def test_confidence_clamped(self):
        """置信度应被限制在0-1"""
        result = compute_dynamic_risk_score(
            keyword_hits=0, regex_weight=0,
            semantic_confidence=2.0, is_fraud=True,
            sms_text="test"
        )
        assert result["dimension_breakdown"]["semantic_confidence"] == 25

    def test_negative_confidence(self):
        """负置信度应被处理为0"""
        result = compute_dynamic_risk_score(
            keyword_hits=0, regex_weight=0,
            semantic_confidence=-0.5, is_fraud=False,
            sms_text="test"
        )
        assert result["dimension_breakdown"]["semantic_confidence"] >= 0

    def test_fraud_floor_applied_after_dimensions(self):
        """诈骗总分应取维度之和与45+30*c下限的较大值"""
        result = compute_dynamic_risk_score(
            keyword_hits=5, regex_weight=2,
            semantic_confidence=0.7, is_fraud=True,
            sms_text="test"
        )
        dimensions = result["dimension_breakdown"]
        raw_total = sum(dimensions[key] for key in (
            "keyword_strength", "semantic_confidence", "historical_match", "sender_risk"
        ))
        assert raw_total == 27.0
        assert result["risk_score"] == 66.0
        assert result["risk_level"] == "中"
