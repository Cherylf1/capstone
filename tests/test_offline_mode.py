# tests/test_offline_mode.py
# 离线模式单元测试
from unittest.mock import patch, MagicMock
from fraud_detector import (
    is_offline_mode, check_ollama_available,
    _offline_fallback, get_system_status, _offline_cache
)


class TestOfflineMode:
    def setup_method(self):
        """每个测试前清除缓存"""
        _offline_cache["offline"] = None
        _offline_cache["checked_at"] = 0

    def test_check_ollama_available_true(self):
        """Ollama可用时应返回True"""
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_resp = MagicMock()
            mock_resp.status = 200
            mock_resp.__enter__ = MagicMock(return_value=mock_resp)
            mock_resp.__exit__ = MagicMock(return_value=False)
            mock_urlopen.return_value = mock_resp
            assert check_ollama_available() is True

    def test_check_ollama_available_false(self):
        """Ollama不可用时应返回False"""
        with patch("urllib.request.urlopen", side_effect=ConnectionError("refused")):
            assert check_ollama_available() is False

    def test_is_offline_mode_when_available(self):
        """Ollama可用时不应处于离线模式"""
        with patch("fraud_detector.check_ollama_available", return_value=True):
            assert is_offline_mode() is False

    def test_is_offline_mode_when_unavailable(self):
        """Ollama不可用时应处于离线模式"""
        with patch("fraud_detector.check_ollama_available", return_value=False):
            assert is_offline_mode() is True

    def test_offline_fallback_fraud_sms(self):
        """离线模式下诈骗短信应被规则引擎识别"""
        sms = "【公安局】您涉嫌洗钱，请转入安全账户 6222123456788888，立即逮捕！"
        result = _offline_fallback(sms)
        assert result.is_fraud is True
        assert "offline" in result.detect_layer

    def test_offline_fallback_normal_sms(self):
        """离线模式下正常短信应被放行"""
        sms = "【顺丰速运】您的快递已到驿站，取件码 8-2-301"
        result = _offline_fallback(sms)
        assert result.is_fraud is False

    def test_offline_fallback_ambiguous_sms(self):
        """离线模式下模糊短信应保守放行"""
        sms = "你好，最近怎么样？"
        result = _offline_fallback(sms)
        assert result.is_fraud is False
        assert result.confidence <= 0.5

    def test_system_status_all_local(self):
        """系统状态应标记all_local=True"""
        status = get_system_status()
        assert status["all_local"] is True
        assert status["data_upload"] is False
        assert status["external_apis"] == []

    def test_system_status_fields(self):
        """系统状态应包含必要字段"""
        status = get_system_status()
        assert "offline_mode" in status
        assert "ollama_available" in status
        assert "llm_model" in status
        assert "rule_engine" in status

    def test_offline_result_has_risk_score(self):
        """离线模式结果应包含risk_score"""
        result = _offline_fallback("测试短信")
        assert hasattr(result, "risk_score")
        assert 0 <= result.risk_score <= 100
