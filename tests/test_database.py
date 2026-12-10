# tests/test_database.py
# SQLite 数据库单元测试
import os
import tempfile
import pytest
import database as db


TEST_USER_ID = 101


@pytest.fixture
def temp_db():
    """使用临时数据库文件，避免污染生产数据"""
    tmp = tempfile.mktemp(suffix=".db")
    original_path = db.DB_PATH
    original_conn = db._conn
    db.DB_PATH = tmp
    db._conn = None  # 重置连接
    db.get_conn()  # 初始化新数据库
    yield db
    # 清理：先关闭连接再删文件
    if db._conn:
        db._conn.close()
        db._conn = None
    db.DB_PATH = original_path
    if os.path.exists(tmp):
        try:
            os.unlink(tmp)
        except PermissionError:
            pass  # Windows 上偶尔有延迟，忽略


class TestDatabase:
    def test_add_and_get_report(self, temp_db):
        """添加举报记录后应能查询到"""
        rid = temp_db.add_report(
            user_id=TEST_USER_ID,
            sms_content="Test fraud SMS",
            fraud_type="Phishing Link",
            risk_level="高",
            risk_score=85.5,
            detect_reason="Test reason",
        )
        assert rid > 0
        reports = temp_db.get_reports(TEST_USER_ID)
        assert len(reports) >= 1
        assert reports[0]["sms_content"] == "Test fraud SMS"

    def test_count_reports(self, temp_db):
        """计数应准确"""
        initial = temp_db.count_reports(TEST_USER_ID)
        temp_db.add_report(TEST_USER_ID, "test1", "Type1", "高", 50.0, "reason1")
        temp_db.add_report(TEST_USER_ID, "test2", "Type2", "低", 10.0, "reason2")
        assert temp_db.count_reports(TEST_USER_ID) == initial + 2

    def test_clear_reports(self, temp_db):
        """清空后计数应为0"""
        temp_db.add_report(TEST_USER_ID, "test", "Type", "高", 50.0, "reason")
        temp_db.clear_reports(TEST_USER_ID)
        assert temp_db.count_reports(TEST_USER_ID) == 0

    def test_filter_by_fraud_type(self, temp_db):
        """按诈骗类型筛选应生效"""
        temp_db.add_report(TEST_USER_ID, "fraud1", "Phishing", "高", 80.0, "r1")
        temp_db.add_report(TEST_USER_ID, "fraud2", "Prize", "中", 50.0, "r2")
        phishing = temp_db.get_reports(TEST_USER_ID, fraud_type="Phishing")
        assert all(r["fraud_type"] == "Phishing" for r in phishing)

    def test_reports_are_user_scoped(self, temp_db):
        """不同用户的举报记录不能互相读取或清除"""
        other_user = TEST_USER_ID + 1
        temp_db.add_report(TEST_USER_ID, "private-a", "TypeA", "高", 80.0, "r")
        temp_db.add_report(other_user, "private-b", "TypeB", "低", 10.0, "r")
        assert [r["sms_content"] for r in temp_db.get_reports(TEST_USER_ID)] == ["private-a"]
        assert [r["sms_content"] for r in temp_db.get_reports(other_user)] == ["private-b"]
        temp_db.clear_reports(TEST_USER_ID)
        assert temp_db.count_reports(TEST_USER_ID) == 0
        assert temp_db.count_reports(other_user) == 1

    def test_add_and_get_log(self, temp_db):
        """添加日志后应能查询到"""
        temp_db.add_log(TEST_USER_ID, "test_action", "test detail", "success")
        logs = temp_db.get_logs(TEST_USER_ID)
        assert len(logs) >= 1
        assert logs[0]["action"] == "test_action"

    def test_add_fraud_type(self, temp_db):
        """添加自定义类型应成功"""
        result = temp_db.add_fraud_type(TEST_USER_ID, "New Scam Type", "description")
        assert result is True
        types = temp_db.get_fraud_types(TEST_USER_ID)
        assert any(t["name"] == "New Scam Type" for t in types)

    def test_duplicate_fraud_type_rejected(self, temp_db):
        """重复类型应被拒绝"""
        temp_db.add_fraud_type(TEST_USER_ID, "Dup Type", "desc")
        result = temp_db.add_fraud_type(TEST_USER_ID, "Dup Type", "desc2")
        assert result is False

    def test_delete_fraud_type(self, temp_db):
        """删除类型应成功"""
        temp_db.add_fraud_type(TEST_USER_ID, "ToDelete", "desc")
        result = temp_db.delete_fraud_type(TEST_USER_ID, "ToDelete")
        assert result is True
        types = temp_db.get_fraud_types(TEST_USER_ID)
        assert not any(t["name"] == "ToDelete" for t in types)

    def test_pending_labels(self, temp_db):
        """待标注样本的添加和标注应正常"""
        lid = temp_db.add_pending_label(
            TEST_USER_ID, "uncertain sms", False, "Unknown", 0.5, 35.0
        )
        assert lid > 0
        pending = temp_db.get_pending_labels(TEST_USER_ID, only_unlabeled=True)
        assert len(pending) >= 1
        temp_db.label_pending(TEST_USER_ID, lid, True, "false_negative", "add keyword")
        pending_after = temp_db.get_pending_labels(TEST_USER_ID, only_unlabeled=True)
        assert len(pending_after) == 0

    def test_label_stats(self, temp_db):
        """标注统计应准确"""
        lid = temp_db.add_pending_label(TEST_USER_ID, "sms", False, "Unknown", 0.5, 30.0)
        temp_db.label_pending(TEST_USER_ID, lid, True, "false_negative", "suggestion")
        stats = temp_db.get_label_stats(TEST_USER_ID)
        assert stats["total"] == 1
        assert stats["labeled"] == 1
        assert stats["false_negatives"] == 1

    def test_fraud_type_distribution(self, temp_db):
        """类型分布统计应正常"""
        temp_db.add_report(TEST_USER_ID, "r1", "TypeA", "高", 80.0, "r")
        temp_db.add_report(TEST_USER_ID, "r2", "TypeA", "中", 50.0, "r")
        temp_db.add_report(TEST_USER_ID, "r3", "TypeB", "低", 10.0, "r")
        dist = temp_db.get_fraud_type_distribution(TEST_USER_ID)
        type_a = [d for d in dist if d["fraud_type"] == "TypeA"]
        assert type_a[0]["count"] == 2
