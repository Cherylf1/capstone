# database.py
# SQLite 数据库层：多租户数据隔离
# 所有表均含 user_id 字段，每个用户只能访问自己的数据
# 表：report_records、operation_logs、custom_fraud_types、pending_labels

import sqlite3
import json
import os
from datetime import datetime

from sms_parser import strip_forward_footer

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fraud_system.db")
JSON_DIR = os.path.dirname(os.path.abspath(__file__))

_conn = None


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _init_tables()
        _migrate_from_json()
    return _conn


def _init_tables():
    conn = _conn
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS report_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 0,
            sms_content TEXT NOT NULL,
            fraud_type TEXT,
            risk_level TEXT,
            risk_score REAL DEFAULT 0,
            detect_reason TEXT,
            detect_layer TEXT,
            sender_phone TEXT,
            detail_json TEXT,
            report_time TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS operation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 0,
            time TEXT,
            action TEXT,
            detail TEXT,
            result TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS custom_fraud_types (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 0,
            name TEXT NOT NULL,
            description TEXT,
            keywords TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, name)
        );

        CREATE TABLE IF NOT EXISTS pending_labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 0,
            sms_content TEXT NOT NULL,
            predicted_fraud INTEGER,
            predicted_type TEXT,
            confidence REAL,
            risk_score REAL,
            user_label INTEGER,
            feedback TEXT,
            rule_suggestion TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            labeled_at TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS normal_sms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL DEFAULT 0,
            sms_content TEXT NOT NULL,
            source TEXT,
            category TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_reports_time ON report_records(report_time);
        CREATE INDEX IF NOT EXISTS idx_normal_user ON normal_sms(user_id);
    """)
    conn.commit()
    # 兼容已有数据库：先添加 user_id 列
    for table in ["report_records", "operation_logs", "custom_fraud_types", "pending_labels", "normal_sms"]:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
            conn.commit()
        except Exception:
            pass
    # 兼容已有数据库：举报详情 JSON 列（可解释性抽屉使用）
    try:
        conn.execute("ALTER TABLE report_records ADD COLUMN detail_json TEXT")
        conn.commit()
    except Exception:
        pass
    # 再创建 user_id 索引（必须在列存在之后）
    for table, idx in [("report_records", "idx_reports_user"), ("operation_logs", "idx_logs_user"),
                        ("custom_fraud_types", "idx_types_user"), ("pending_labels", "idx_pending_user"),
                        ("normal_sms", "idx_normal_user")]:
        try:
            conn.execute(f"CREATE INDEX IF NOT EXISTS {idx} ON {table}(user_id)")
            conn.commit()
        except Exception:
            pass


def _migrate_from_json():
    """首次启动从 JSON 迁移，数据归 user_id=0（历史/演示共享数据）。
    注意：user_id=0 是历史遗留迁移桶，不属于任何真实账号；前端按 401 收紧后，
    未登录请求不会再落到此桶，桶 0 数据仅作归档参考，不计入任何用户统计。"""
    conn = _conn
    report_json = os.path.join(JSON_DIR, "report_records.json")
    if os.path.exists(report_json):
        count = conn.execute("SELECT COUNT(*) FROM report_records").fetchone()[0]
        if count == 0:
            try:
                with open(report_json, "r", encoding="utf-8") as f:
                    records = json.load(f)
                for r in records:
                    conn.execute("""
                        INSERT OR IGNORE INTO report_records
                        (user_id, sms_content, fraud_type, risk_level, risk_score, detect_reason, detect_layer, report_time)
                        VALUES (0, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        r.get("sms_content", ""), r.get("fraud_type", ""),
                        r.get("risk_level", ""), r.get("risk_score", 0),
                        r.get("detect_reason", ""), r.get("detect_layer", ""),
                        r.get("report_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    ))
                conn.commit()
                print(f"[DB] Migrated {len(records)} report records (user_id=0)")
            except Exception as e:
                print(f"[DB] Report migration skipped: {e}")

    logs_json = os.path.join(JSON_DIR, "operation_logs.json")
    if os.path.exists(logs_json):
        count = conn.execute("SELECT COUNT(*) FROM operation_logs").fetchone()[0]
        if count == 0:
            try:
                with open(logs_json, "r", encoding="utf-8") as f:
                    logs = json.load(f)
                for l in logs:
                    conn.execute("""
                        INSERT OR IGNORE INTO operation_logs (user_id, time, action, detail, result)
                        VALUES (0, ?, ?, ?, ?)
                    """, (l.get("time", ""), l.get("action", ""), l.get("detail", ""), l.get("result", "")))
                conn.commit()
                print(f"[DB] Migrated {len(logs)} operation logs (user_id=0)")
            except Exception as e:
                print(f"[DB] Logs migration skipped: {e}")


# ========== 举报记录 CRUD（按 user_id 隔离） ==========

def add_report(user_id: int, sms_content: str, fraud_type: str, risk_level: str,
               risk_score: float = 0, detect_reason: str = "", detect_layer: str = "",
               sender_phone: str = "", detail_json: str = "") -> int:
    conn = get_conn()
    sms_content = strip_forward_footer(sms_content)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute("""
        INSERT INTO report_records (user_id, sms_content, fraud_type, risk_level, risk_score, detect_reason, detect_layer, sender_phone, detail_json, report_time)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (user_id, sms_content, fraud_type, risk_level, risk_score, detect_reason, detect_layer, sender_phone, detail_json, now))
    conn.commit()
    return cur.lastrowid


def get_reports(user_id: int, limit: int = 500, offset: int = 0,
                fraud_type: str = None, risk_level: str = None, keyword: str = None) -> list[dict]:
    conn = get_conn()
    query = "SELECT * FROM report_records WHERE user_id = ?"
    params = [user_id]
    if fraud_type:
        query += " AND fraud_type = ?"
        params.append(fraud_type)
    if risk_level:
        query += " AND risk_level = ?"
        params.append(risk_level)
    if keyword:
        query += " AND sms_content LIKE ?"
        params.append(f"%{keyword}%")
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def count_reports(user_id: int, fraud_type: str = None, risk_level: str = None) -> int:
    conn = get_conn()
    query = "SELECT COUNT(*) FROM report_records WHERE user_id = ?"
    params = [user_id]
    if fraud_type:
        query += " AND fraud_type = ?"
        params.append(fraud_type)
    if risk_level:
        query += " AND risk_level = ?"
        params.append(risk_level)
    return conn.execute(query, params).fetchone()[0]


def clear_reports(user_id: int):
    conn = get_conn()
    conn.execute("DELETE FROM report_records WHERE user_id = ?", (user_id,))
    conn.commit()


def delete_report(user_id: int, report_id: int) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM report_records WHERE id = ? AND user_id = ?", (report_id, user_id))
    conn.commit()
    return cur.rowcount > 0


def get_all_report_contents(user_id: int) -> list[dict]:
    """获取当前用户的所有举报记录，供 RAG 向量化使用"""
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, sms_content, fraud_type, risk_level FROM report_records WHERE user_id = ?",
        (user_id,)
    ).fetchall()
    return [dict(r) for r in rows]


# ========== 全局统计（管理后台用，跨所有用户） ==========

def get_all_reports(limit: int = 500) -> list[dict]:
    """获取所有用户的举报记录（管理后台用）"""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM report_records ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def get_all_logs(limit: int = 500) -> list[dict]:
    """获取所有用户的操作日志（管理后台用）"""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM operation_logs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def count_all_reports() -> int:
    """所有用户的举报总数"""
    conn = get_conn()
    return conn.execute("SELECT COUNT(*) FROM report_records").fetchone()[0]


def count_all_logs() -> int:
    """所有用户的日志总数"""
    conn = get_conn()
    return conn.execute("SELECT COUNT(*) FROM operation_logs").fetchone()[0]


def get_user_report_counts() -> list[dict]:
    """按用户分组的举报数量统计"""
    conn = get_conn()
    rows = conn.execute(
        "SELECT user_id, COUNT(*) as cnt FROM report_records GROUP BY user_id ORDER BY cnt DESC"
    ).fetchall()
    return [dict(r) for r in rows]


# ========== 操作日志 CRUD（按 user_id 隔离） ==========

def add_log(user_id: int, action: str, detail: str, result: str = "success"):
    conn = get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT INTO operation_logs (user_id, time, action, detail, result) VALUES (?, ?, ?, ?, ?)",
        (user_id, now, action, detail, result)
    )
    conn.commit()


def get_logs(user_id: int, limit: int = 500) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM operation_logs WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit)
    ).fetchall()
    return [dict(r) for r in rows]


def clear_logs(user_id: int):
    conn = get_conn()
    conn.execute("DELETE FROM operation_logs WHERE user_id = ?", (user_id,))
    conn.commit()


# ========== 自定义诈骗类型 CRUD（按 user_id 隔离） ==========

def add_fraud_type(user_id: int, name: str, description: str = "", keywords: list = None) -> bool:
    conn = get_conn()
    try:
        conn.execute(
            "INSERT INTO custom_fraud_types (user_id, name, description, keywords) VALUES (?, ?, ?, ?)",
            (user_id, name, description, json.dumps(keywords or [], ensure_ascii=False))
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def get_fraud_types(user_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM custom_fraud_types WHERE user_id = ? ORDER BY id",
        (user_id,)
    ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        try:
            d["keywords"] = json.loads(d.get("keywords", "[]"))
        except Exception:
            d["keywords"] = []
        result.append(d)
    return result


def delete_fraud_type(user_id: int, name: str) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM custom_fraud_types WHERE name = ? AND user_id = ?", (name, user_id))
    conn.commit()
    return cur.rowcount > 0


# ========== 主动学习：待标注样本（按 user_id 隔离） ==========

def add_pending_label(user_id: int, sms_content: str, predicted_fraud: bool,
                      predicted_type: str, confidence: float, risk_score: float) -> int:
    conn = get_conn()
    sms_content = strip_forward_footer(sms_content)
    # 去重：同一用户下同一条未标注短信不重复入队
    existing = conn.execute(
        "SELECT id FROM pending_labels WHERE user_id = ? AND sms_content = ? AND user_label IS NULL LIMIT 1",
        (user_id, sms_content)
    ).fetchone()
    if existing:
        return int(existing[0])
    cur = conn.execute("""
        INSERT INTO pending_labels (user_id, sms_content, predicted_fraud, predicted_type, confidence, risk_score)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (user_id, sms_content, 1 if predicted_fraud else 0, predicted_type, confidence, risk_score))
    conn.commit()
    return cur.lastrowid


def seed_demo_pending_labels(user_id: int) -> int:
    """为演示/答辩播种几条待标注样本；已存在同内容则跳过"""
    demos = [
        ("【银行】您的账户于今日14:20在异地登录，若非本人操作请立即点击 http://bank-secure-check.com 验证身份，否则账户将被冻结。", 1, "Impersonating Customer Service", 0.52, 48),
        ("【顺丰】您的快递已放置小区驿站，取件码 3-2-108，营业时间 8:00-21:00，请及时领取。", 0, "Normal", 0.46, 18),
        ("您好，我是您领导，明天上午来我办公室一趟，有个项目要当面谈，收到请回复。", 1, "Impersonating Acquaintance", 0.48, 42),
        ("【活动中心】您有一份会员积分即将清零，可兑换空气炸锅，点击 t.cn/A6xk2 领取，逾期作废。", 1, "Normal", 0.55, 36),
        ("【医院】您预约的体检时间为11月22日上午8:30，请空腹前往门诊三楼体检中心，携带身份证。", 0, "Normal", 0.44, 12),
    ]
    added = 0
    conn = get_conn()
    for content, pred, ptype, conf, score in demos:
        exists = conn.execute(
            "SELECT id FROM pending_labels WHERE user_id = ? AND sms_content = ? LIMIT 1",
            (user_id, content)
        ).fetchone()
        if exists:
            continue
        add_pending_label(user_id, content, bool(pred), ptype, conf, score)
        added += 1
    return added


def get_pending_labels(user_id: int, only_unlabeled: bool = True, limit: int = 100) -> list[dict]:
    conn = get_conn()
    query = "SELECT * FROM pending_labels WHERE user_id = ?"
    params = [user_id]
    if only_unlabeled:
        query += " AND user_label IS NULL"
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def label_pending(user_id: int, label_id: int, user_label: bool,
                  feedback: str = "", rule_suggestion: str = ""):
    conn = get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        UPDATE pending_labels SET user_label = ?, feedback = ?, rule_suggestion = ?, labeled_at = ?
        WHERE id = ? AND user_id = ?
    """, (1 if user_label else 0, feedback, rule_suggestion, now, label_id, user_id))
    conn.commit()


def get_label_stats(user_id: int) -> dict:
    conn = get_conn()
    total = conn.execute("SELECT COUNT(*) FROM pending_labels WHERE user_id = ?", (user_id,)).fetchone()[0]
    labeled = conn.execute("SELECT COUNT(*) FROM pending_labels WHERE user_id = ? AND user_label IS NOT NULL", (user_id,)).fetchone()[0]
    unlabeled = total - labeled
    fp = conn.execute("SELECT COUNT(*) FROM pending_labels WHERE user_id = ? AND feedback = 'false_positive'", (user_id,)).fetchone()[0]
    fn = conn.execute("SELECT COUNT(*) FROM pending_labels WHERE user_id = ? AND feedback = 'false_negative'", (user_id,)).fetchone()[0]
    return {"total": total, "labeled": labeled, "unlabeled": unlabeled,
            "false_positives": fp, "false_negatives": fn}


# ========== 统计查询（按 user_id 隔离） ==========

def get_fraud_type_distribution(user_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT fraud_type, COUNT(*) as count FROM report_records
        WHERE user_id = ? GROUP BY fraud_type ORDER BY count DESC
    """, (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_risk_level_distribution(user_id: int) -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT risk_level, COUNT(*) as count FROM report_records
        WHERE user_id = ? GROUP BY risk_level ORDER BY count DESC
    """, (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_recent_reports(user_id: int, limit: int = 10) -> list[dict]:
    return get_reports(user_id, limit=limit)


# ========== 时间序列统计（按 user_id 隔离） ==========

def get_daily_fraud_counts(user_id: int, days: int = 30) -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT date(report_time) as day, COUNT(*) as cnt
        FROM report_records
        WHERE user_id = ? AND report_time >= date('now', ?)
        GROUP BY date(report_time) ORDER BY day
    """, (user_id, f"-{days} days")).fetchall()
    return [dict(r) for r in rows]


def get_daily_type_distribution(user_id: int, days: int = 30) -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT date(report_time) as day, fraud_type, COUNT(*) as cnt
        FROM report_records
        WHERE user_id = ? AND report_time >= date('now', ?)
        GROUP BY date(report_time), fraud_type ORDER BY day
    """, (user_id, f"-{days} days")).fetchall()
    return [dict(r) for r in rows]


def get_daily_avg_risk_score(user_id: int, days: int = 30) -> list[dict]:
    conn = get_conn()
    rows = conn.execute("""
        SELECT date(report_time) as day, AVG(risk_score) as avg_score
        FROM report_records
        WHERE user_id = ? AND report_time >= date('now', ?)
        GROUP BY date(report_time) ORDER BY day
    """, (user_id, f"-{days} days")).fetchall()
    return [dict(r) for r in rows]


def get_trend_data(user_id: int, days: int = 30) -> dict:
    return {
        "daily_counts": get_daily_fraud_counts(user_id, days),
        "type_distribution": get_daily_type_distribution(user_id, days),
        "avg_risk_scores": get_daily_avg_risk_score(user_id, days),
    }


if __name__ == "__main__":
    conn = get_conn()
    print("=== Database initialized (multi-tenant) ===")
    for uid in [0, 1]:
        print(f"\nUser {uid}:")
        print(f"  Reports: {count_reports(uid)}")
        print(f"  Logs: {len(get_logs(uid))}")
        print(f"  Types: {len(get_fraud_types(uid))}")
        print(f"  Pending: {get_label_stats(uid)}")


# ========== 正常短信样本管理（独立表，不出现在举报平台） ==========

def add_normal_sms(user_id: int, sms_content: str, source: str = "manual", category: str = "general") -> int:
    """添加一条正常短信样本"""
    conn = get_conn()
    sms_content = strip_forward_footer(sms_content)
    cur = conn.execute(
        "INSERT INTO normal_sms (user_id, sms_content, source, category) VALUES (?, ?, ?, ?)",
        (user_id, sms_content, source, category)
    )
    conn.commit()
    return cur.lastrowid


def get_normal_sms(user_id: int, limit: int = 500, offset: int = 0,
                   keyword: str = None, category: str = None) -> list[dict]:
    """获取当前用户的正常短信样本"""
    conn = get_conn()
    query = "SELECT * FROM normal_sms WHERE user_id = ?"
    params = [user_id]
    if keyword:
        query += " AND sms_content LIKE ?"
        params.append(f"%{keyword}%")
    if category:
        query += " AND category = ?"
        params.append(category)
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def count_normal_sms(user_id: int, category: str = None) -> int:
    """统计当前用户的正常短信样本数量"""
    conn = get_conn()
    query = "SELECT COUNT(*) FROM normal_sms WHERE user_id = ?"
    params = [user_id]
    if category:
        query += " AND category = ?"
        params.append(category)
    return conn.execute(query, params).fetchone()[0]


def count_detected_normal_sms(user_id: int) -> int:
    """统计检测后判定为正常的样本数。

    只统计由检测流程自动写入的样本（单条检测/批量检测），排除手工或默认导入的样本；
    并按短信内容去重，避免同一条短信被重复检测时反复累加。
    """
    conn = get_conn()
    row = conn.execute(
        "SELECT COUNT(DISTINCT sms_content) FROM normal_sms "
        "WHERE user_id = ? AND source IN ('detected_normal', 'batch_detected_normal')",
        (user_id,)
    ).fetchone()
    return row[0] or 0


def delete_normal_sms(user_id: int, sms_id: int) -> bool:
    """删除一条正常短信样本"""
    conn = get_conn()
    cur = conn.execute("DELETE FROM normal_sms WHERE id = ? AND user_id = ?", (sms_id, user_id))
    conn.commit()
    return cur.rowcount > 0


def clear_normal_sms(user_id: int):
    """清空当前用户的正常短信样本"""
    conn = get_conn()
    conn.execute("DELETE FROM normal_sms WHERE user_id = ?", (user_id,))
    conn.commit()


def get_all_normal_sms(limit: int = 5000) -> list[dict]:
    """获取所有用户的正常短信样本（评估用，跨用户）"""
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM normal_sms ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def count_all_normal_sms() -> int:
    """所有用户的正常短信样本总数"""
    conn = get_conn()
    return conn.execute("SELECT COUNT(*) FROM normal_sms").fetchone()[0]


def count_all_custom_types() -> int:
    """所有用户的自定义诈骗类型总数"""
    conn = get_conn()
    try:
        return conn.execute("SELECT COUNT(*) FROM custom_fraud_types").fetchone()[0]
    except Exception:
        return 0


def get_all_custom_types() -> list[dict]:
    """获取所有用户的自定义诈骗类型"""
    conn = get_conn()
    try:
        rows = conn.execute("SELECT * FROM custom_fraud_types ORDER BY user_id, id").fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def init_default_normal_sms(user_id: int = 0):
    """初始化默认正常短信样本（如果该用户还没有数据）"""
    if count_normal_sms(user_id) > 0:
        return 0  # 已有数据，不重复初始化
    default_samples = [
        ("[SF Express] Hello, your package (tracking number SF1528839201) has arrived at the community pickup station located at No.88, Building 3, Luming Community. Your pickup code is 8-2-301. The station is open daily from 8:00 AM to 9:00 PM. Please pick up your parcel within 3 days to avoid return.", "express"),
        ("[ZTO Express] Your parcel (tracking ZTO7766554433) has been delivered to the front desk of your residential compound. The pickup code is 1-2-305. Please collect it at your earliest convenience.", "express"),
        ("[ICBC] Account notification: Your savings account ending 8888 received a credit of 5,000.00 RMB at 09:15 AM on October 1st. This transaction is labeled as 'salary deposit' from your employer. Your current account balance is now 12,345.67 RMB.", "bank"),
        ("[China Construction Bank] Transaction alert: Your debit card ending 6666 was used for a purchase of 328.50 RMB at Hema Fresh Supermarket at 18:42 on October 2nd. Your remaining account balance is 8,900.00 RMB.", "bank"),
        ("[China Merchants Bank] Your credit card statement for the September billing cycle is now available. The total amount due is 2,350.00 RMB, with a minimum payment of 235.00 RMB. The payment due date is October 15th.", "bank"),
        ("[China Mobile] Monthly usage summary for September: You have used 58.00 RMB of your monthly plan fee, with remaining data balance of 2.3 GB and 120 free minutes. Your current plan will auto-renew on October 1st.", "carrier"),
        ("[China Unicom] Balance reminder: Your prepaid account currently has a balance of 35.60 RMB. Based on your average monthly usage of approximately 45 RMB, your balance may be insufficient to cover the next billing cycle.", "carrier"),
        ("[WeChat Verification] You are currently attempting to log in to your WeChat account from a new device. Your verification code is 888888. This code will expire in 5 minutes. Never share this code with anyone.", "verification"),
        ("[Alipay] Identity verification code: 666666. You are performing an identity verification operation on your Alipay account. This code is valid for 10 minutes. Alipay staff will never ask you for this code.", "verification"),
        ("[Meeting Reminder] This is a friendly reminder that the weekly project meeting is scheduled for tomorrow (Wednesday) at 10:00 AM in Meeting Room 3 on the 3rd floor. The agenda includes Q4 progress review and sprint planning.", "work"),
        ("[Calendar Reminder] Your dental appointment is confirmed for October 15th at 2:00 PM at Bright Smile Dental Clinic. Dr. Wang will perform your routine check-up and cleaning. Please arrive 10 minutes early.", "medical"),
        ("[Mom] Hi sweetie, are you coming home for dinner this weekend? I bought fresh pork belly from the market this morning and I'm planning to make your favorite braised pork. Also got some hairy crabs since they're in season now.", "personal"),
        ("[University Notice] Dear student, this is a reminder that the course selection period for the spring semester opens on October 20th at 9:00 AM. Please log in to the academic system using your student ID and password to select your courses.", "education"),
        ("[Air China] Flight reminder: Your booking CA1832 from Wenzhou (WNZ) to Beijing (PEK) is confirmed. Departure: October 20th at 14:35, Arrival: 17:20. Terminal 2 at Wenzhou Longwan International Airport.", "travel"),
        ("[Hilton Hotel] Reservation confirmed: Booking #HT887766. Guest: Mr. Zhang. Check-in: October 25th, Check-out: October 27th. Room type: Deluxe King Room, 2 nights. Rate: 688 RMB/night (incl. breakfast).", "travel"),
        ("[Meituan Waimai] Your food order #MT2024100888 has been picked up by the courier and is on its way. Estimated delivery time: 25 minutes. Restaurant: Lao Wang Beef Noodle. Total: 45.50 RMB.", "food"),
        ("[Parking Payment] Your vehicle (license plate Zhe C·88A88) exited the Wenzhou International Convention Center parking lot at 16:42 today. Parking duration: 3 hours 15 minutes. Parking fee: 15.00 RMB.", "utility"),
        ("[City Library] Reminder: The following books borrowed under your library card (No. WZ20240088) are due on October 20th: 'Deep Learning' by Ian Goodfellow, 'Designing Data-Intensive Applications' by Martin Kleppmann.", "education"),
        ("[Anytime Fitness] Membership reminder: Your monthly gym membership (ID: AF887766) will be auto-renewed on October 15th at 199 RMB/month. Recent check-in: October 8th at 19:30. You have attended 12 sessions this month.", "health"),
        ("[Water Supply Company] Billing notification: Your water bill for the period September 1st to September 30th is now available. Account: WZ88776655. Water consumption: 12 cubic meters. Amount due: 45.60 RMB. Due date: October 20th.", "utility"),
    ]
    for content_text, category in default_samples:
        add_normal_sms(user_id, content_text, source="default", category=category)
    return len(default_samples)
