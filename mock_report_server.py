# mock_report_server.py
# 模拟反诈举报平台（本地版）- 多租户数据隔离
# 所有接口通过 X-User-ID header 识别用户，数据完全隔离
from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
import json
import os
import io
import html
import database as db

app = FastAPI(title="Mock Anti-Fraud Report Platform")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _get_uid(x_user_id: Optional[str] = Header(None)) -> int:
    """从 X-User-ID header 提取用户 ID，默认 0"""
    try:
        return int(x_user_id) if x_user_id else 0
    except (ValueError, TypeError):
        return 0


def _append_log(user_id: int, action: str, detail: str, result: str = "success"):
    db.add_log(user_id, action, detail, result)


# ========== 数据模型 ==========

class ReportItem(BaseModel):
    sms_content: str
    fraud_type: str
    risk_level: str
    risk_score: float = 0.0
    detect_reason: str
    detect_layer: str = ""
    detail_json: str = ""
    report_time: str = None


class BatchReportItem(BaseModel):
    items: list[ReportItem]


class FraudTypeItem(BaseModel):
    name: str
    description: str = ""


# ========== 核心 API（全部按 user_id 隔离） ==========

@app.post("/api/report")
def report_sms(item: ReportItem, x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    item.report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_id = db.add_report(
        user_id=uid,
        sms_content=item.sms_content,
        fraud_type=item.fraud_type,
        risk_level=item.risk_level,
        risk_score=item.risk_score,
        detect_reason=item.detect_reason,
        detect_layer=item.detect_layer,
        detail_json=item.detail_json or "",
    )
    _append_log(uid, "report", f"type={item.fraud_type}, risk={item.risk_level}, score={item.risk_score}")
    return {"code": 200, "message": "Report submitted successfully.", "report_id": report_id}


@app.post("/api/batch_report")
def batch_report_sms(batch: BatchReportItem, x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    added = 0
    for item in batch.items:
        db.add_report(
            user_id=uid,
            sms_content=item.sms_content,
            fraud_type=item.fraud_type,
            risk_level=item.risk_level,
            risk_score=item.risk_score,
            detect_reason=item.detect_reason,
            detect_layer=item.detect_layer,
            detail_json=item.detail_json or "",
        )
        added += 1
    _append_log(uid, "batch_report", f"added={added}")
    return {"code": 200, "message": f"Batch report completed, {added} records added.", "count": added}


@app.get("/api/reports")
def get_reports(x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    records = db.get_reports(uid, limit=1000)
    return {"total": len(records), "data": records}


@app.delete("/api/reports")
def clear_reports(x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    db.clear_reports(uid)
    _append_log(uid, "clear_reports", "All records cleared")
    return {"code": 200, "message": "All report records cleared."}


@app.get("/api/export/excel")
def export_excel(x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment

    records = db.get_reports(uid, limit=10000)
    wb = Workbook()
    ws = wb.active
    ws.title = "Reports"

    headers = ["ID", "Report Time", "Fraud Type", "Risk Level", "Risk Score", "SMS Content", "Detection Reason"]
    header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center")

    for i, rec in enumerate(records, 2):
        ws.cell(row=i, column=1, value=i - 1)
        ws.cell(row=i, column=2, value=rec.get("report_time", ""))
        ws.cell(row=i, column=3, value=rec.get("fraud_type", ""))
        ws.cell(row=i, column=4, value=rec.get("risk_level", ""))
        ws.cell(row=i, column=5, value=rec.get("risk_score", 0))
        ws.cell(row=i, column=6, value=rec.get("sms_content", ""))
        ws.cell(row=i, column=7, value=rec.get("detect_reason", ""))

    widths = [6, 22, 28, 12, 12, 50, 50]
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + col)].width = w

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    _append_log(uid, "export_excel", f"records={len(records)}")
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="report_records.xlsx"'}
    )


@app.get("/api/logs")
def get_logs(x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    logs = db.get_logs(uid, limit=200)
    return {"total": len(logs), "data": logs}


# ========== 诈骗类型管理（按 user_id 隔离） ==========

DEFAULT_TYPES = [
    {"name": "Impersonating Police", "description": "冒充公检法机关"},
    {"name": "Prize Scam", "description": "虚假中奖"},
    {"name": "Brushing Job Scam", "description": "刷单返利"},
    {"name": "Impersonating Customer Service", "description": "冒充客服"},
    {"name": "Loan Scam", "description": "贷款类诈骗"},
    {"name": "Investment Scam", "description": "投资理财诈骗"},
    {"name": "Phishing Link", "description": "钓鱼链接"},
    {"name": "Impersonating Acquaintance", "description": "冒充熟人"},
    {"name": "Medical Insurance Scam", "description": "医保社保诈骗"},
    {"name": "Points Redemption Scam", "description": "积分兑换诈骗"},
]


@app.get("/api/fraud_types")
def get_fraud_types(x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    custom = db.get_fraud_types(uid)
    all_types = DEFAULT_TYPES + [{"name": t["name"], "description": t["description"]} for t in custom]
    return {"data": all_types}


@app.post("/api/fraud_types")
def add_fraud_type(item: FraudTypeItem, x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    custom = db.get_fraud_types(uid)
    existing_names = [t["name"] for t in DEFAULT_TYPES] + [t["name"] for t in custom]
    if item.name in existing_names:
        return {"code": 400, "message": f"Type '{item.name}' already exists."}
    db.add_fraud_type(uid, item.name, item.description)
    _append_log(uid, "add_fraud_type", f"name={item.name}")
    return {"code": 200, "message": "Fraud type added.", "data": db.get_fraud_types(uid)}


@app.delete("/api/fraud_types/{name}")
def delete_fraud_type(name: str, x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    success = db.delete_fraud_type(uid, name)
    if not success:
        return {"code": 404, "message": f"Custom type '{name}' not found."}
    _append_log(uid, "delete_fraud_type", f"name={name}")
    return {"code": 200, "message": f"Type '{name}' deleted.", "data": db.get_fraud_types(uid)}


# ========== 统计接口（按 user_id 隔离） ==========

@app.get("/api/stats/distribution")
def get_distribution(x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    return {
        "fraud_types": db.get_fraud_type_distribution(uid),
        "risk_levels": db.get_risk_level_distribution(uid),
        "total": db.count_reports(uid),
    }


@app.get("/api/stats/trends")
def get_trends(days: int = 30, x_user_id: Optional[str] = Header(None)):
    uid = _get_uid(x_user_id)
    return db.get_trend_data(uid, days)


# ========== 管理后台页面 ==========

@app.get("/", response_class=HTMLResponse)
def admin_dashboard():
    # 管理页面显示所有用户的汇总数据 + 按用户分组统计
    records = db.get_all_reports(limit=1000)
    total_records = db.count_all_reports()
    total_logs = db.count_all_logs()
    user_stats = db.get_user_report_counts()
    custom_count = db.count_all_custom_types()
    # 从 MySQL 获取注册用户数
    registered_users = 0
    try:
        import auth
        cnx = auth.get_mysql_conn()
        cur = cnx.cursor()
        cur.execute("SELECT COUNT(*) FROM users")
        registered_users = cur.fetchone()[0]
        cur.close()
        cnx.close()
    except Exception:
        registered_users = len(set(us["user_id"] for us in user_stats))
    recent_records = records[:40]
    risk_labels = {"高": "High", "中": "Medium", "低": "Low"}
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    layer_classes = {
        "rule_engine": "l-rule",
        "sender_whitelist": "l-rule",
        "ml_classifier": "l-ml",
        "ml+llm_fusion": "l-fusion",
        "llm": "l-llm",
    }

    record_rows = ""
    for i, r in enumerate(recent_records, 1):
        raw_risk = r.get("risk_level", "") or ""
        risk_class = {"高": "high", "中": "mid", "低": "low"}.get(raw_risk, "unknown")
        risk_label = risk_labels.get(raw_risk, raw_risk or "-")
        raw_layer = r.get("detect_layer", "") or "unknown"
        content = html.escape(r.get("sms_content", "") or "")
        fraud_type = html.escape(r.get("fraud_type", "") or "-")
        layer = html.escape(raw_layer)
        layer_class = layer_classes.get(raw_layer, "l-default")
        report_time = html.escape(r.get("report_time", "") or "")
        date_part, _, time_part = report_time.partition(" ")
        search_blob = " ".join([
            str(r.get("id", "")),
            f"U{r.get('user_id', 0)}",
            risk_label,
            str(r.get("fraud_type", "")),
            raw_layer,
            str(r.get("sms_content", "")),
        ]).lower()
        search_blob = html.escape(search_blob, quote=True).replace("\n", " ")
        record_rows += f"""
        <tr class="report-row" data-risk="{risk_class}" data-search="{search_blob}">
            <td class="c-id">#{r.get('id', '')}</td>
            <td class="c-user"><span class="user-chip">U{r.get('user_id', 0)}</span></td>
            <td class="c-time"><div class="time-date">{date_part}</div><div class="time-clock">{time_part}</div></td>
            <td class="c-risk"><span class="risk {risk_class}"><span class="risk-dot"></span>{risk_label}</span></td>
            <td class="c-type"><span class="type-chip">{fraud_type}</span></td>
            <td class="c-layer"><span class="layer-badge {layer_class}">{layer}</span></td>
            <td class="c-content">
                <div class="content-text">{content}</div>
                <button class="copy-btn" type="button" onclick="copySms(this)" title="Copy SMS content" aria-label="Copy SMS content">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>
                    <span>Copy</span>
                </button>
            </td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzMiAzMiI+PHJlY3Qgd2lkdGg9IjMyIiBoZWlnaHQ9IjMyIiByeD0iNyIgZmlsbD0iIzFlM2E4YSIvPjxwYXRoIGQ9Ik0xNiA1bDggM3Y4YzAgNS0zLjQgOC42LTggMTAtNC42LTEuNC04LTUtOC0xMFY4bDgtM3oiIGZpbGw9IiNmZmZmZmYiLz48cGF0aCBkPSJNMTEuOCAxNi4ybDIuOSAyLjkgNS42LTYiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzFlM2E4YSIgc3Ryb2tlLXdpZHRoPSIyLjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjwvc3ZnPg==">
<title>Anti-Fraud Report Platform (Local Mock)</title>
<style>
    :root {{
        --primary: #1e3a8a;
        --primary-light: #3b82f6;
        --bg: #f4f6fb;
        --card: #ffffff;
        --text: #0f172a;
        --muted: #64748b;
        --border: #e6ebf3;
        --radius: 14px;
        --shadow: 0 1px 2px rgba(15,23,42,.04), 0 14px 34px -22px rgba(15,23,42,.35);
    }}
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
        background: radial-gradient(1100px 420px at 10% -8%, #e6edfb 0%, rgba(230,237,251,0) 62%), var(--bg);
        color: var(--text);
        min-height: 100vh;
        padding: 28px 24px 40px;
        -webkit-font-smoothing: antialiased;
    }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; background: #f1f5f9; padding: 1px 5px; border-radius: 4px; }}
    .shell {{ max-width: 1280px; margin: 0 auto; }}

    /* ---------- header ---------- */
    .topbar {{ display: flex; justify-content: space-between; align-items: center; gap: 18px; flex-wrap: wrap; margin-bottom: 22px; }}
    .brand {{ display: flex; align-items: center; gap: 14px; }}
    .brand-mark {{
        width: 46px; height: 46px; border-radius: 13px; display: grid; place-items: center; color: #fff;
        background: linear-gradient(145deg, #1e3a8a, #1d4ed8);
        box-shadow: 0 8px 18px -8px rgba(30,58,138,.55);
    }}
    .brand-mark svg {{ width: 24px; height: 24px; }}
    .brand h1 {{ font-size: 20px; letter-spacing: -.01em; color: #0f172a; }}
    .brand p {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
    .top-actions {{ display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }}
    .pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }}
    .pill.ver {{ background: #fff; border: 1px solid var(--border); color: #475569; }}
    .pill.live {{ background: #f0fdf4; border: 1px solid #bbf7d0; color: #15803d; }}
    .pulse {{ position: relative; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #22c55e; flex: none; }}
    .pulse::after {{ content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 1px solid rgba(34,197,94,.45); animation: pulse 1.8s ease-out infinite; }}
    @keyframes pulse {{ 0% {{ transform: scale(.7); opacity: .9; }} 70% {{ transform: scale(1.7); opacity: 0; }} 100% {{ opacity: 0; }} }}
    .btn {{ display: inline-flex; align-items: center; gap: 6px; border: 1px solid transparent; border-radius: 9px; padding: 8px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; transition: .15s; font-family: inherit; }}
    .btn svg {{ width: 14px; height: 14px; }}
    .btn.ghost {{ background: #fff; border-color: var(--border); color: #334155; }}
    .btn.ghost:hover {{ border-color: #c7d2fe; color: var(--primary); background: #eaf1fd; }}

    /* ---------- stat cards ---------- */
    .stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }}
    .stat {{
        position: relative; overflow: hidden; background: var(--card); border: 1px solid var(--border);
        border-radius: var(--radius); padding: 18px 18px 16px; box-shadow: var(--shadow);
    }}
    .stat::after {{ content: ""; position: absolute; right: -26px; top: -34px; width: 118px; height: 118px; border-radius: 50%; background: var(--tint); opacity: .75; }}
    .s-reports {{ --accent: #1e3a8a; --tint: #e8eefc; }}
    .s-logs {{ --accent: #15803d; --tint: #dcfce7; }}
    .s-users {{ --accent: #6d28d9; --tint: #ede9fe; }}
    .s-status {{ --accent: #c2410c; --tint: #ffedd5; }}
    .stat-top {{ position: relative; z-index: 1; display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
    .stat-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .07em; font-weight: 700; color: var(--muted); }}
    .stat-icon {{ width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; background: var(--tint); color: var(--accent); }}
    .stat-icon svg {{ width: 17px; height: 17px; }}
    .stat-value {{ position: relative; z-index: 1; font-size: 32px; font-weight: 800; letter-spacing: -.02em; color: var(--accent); margin: 10px 0 2px; font-variant-numeric: tabular-nums; }}
    .stat-value.online {{ display: flex; align-items: center; gap: 9px; font-size: 24px; }}
    .stat-foot {{ position: relative; z-index: 1; font-size: 11.5px; color: var(--muted); }}

    /* ---------- report card ---------- */
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); box-shadow: var(--shadow); padding: 20px; }}
    .card-head {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 12px; }}
    .card-head h2 {{ font-size: 16px; color: #0f172a; letter-spacing: -.01em; }}
    .card-head p {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
    .toolbar {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .search {{ position: relative; display: flex; align-items: center; }}
    .search svg {{ position: absolute; left: 10px; width: 15px; height: 15px; color: #94a3b8; pointer-events: none; }}
    .search input {{
        width: 258px; padding: 8px 12px 8px 32px; border: 1px solid var(--border); border-radius: 9px;
        font-size: 12.5px; font-family: inherit; color: var(--text); background: #fff; outline: none; transition: .15s;
    }}
    .search input:focus {{ border-color: #93c5fd; box-shadow: 0 0 0 3px rgba(59,130,246,.12); }}
    .segmented {{ display: flex; gap: 2px; background: #f1f5f9; padding: 3px; border-radius: 9px; }}
    .chip {{ border: none; background: transparent; padding: 5px 10px; border-radius: 7px; font-size: 12px; font-weight: 600; color: var(--muted); cursor: pointer; font-family: inherit; transition: .12s; }}
    .chip:hover {{ color: var(--text); }}
    .chip.active {{ background: #fff; color: var(--primary); box-shadow: 0 1px 2px rgba(15,23,42,.08); }}
    .table-meta {{ display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: 11.5px; color: #94a3b8; margin: 10px 2px 10px; }}
    .table-meta strong {{ color: #475569; }}

    .table-wrap {{ border: 1px solid var(--border); border-radius: 12px; overflow: auto; max-height: calc(100vh - 330px); min-height: 260px; }}
    table {{ width: 100%; min-width: 1040px; border-collapse: collapse; table-layout: fixed; font-size: 12.5px; }}
    thead th {{
        position: sticky; top: 0; z-index: 2; background: #f8fafc; text-align: left;
        padding: 10px 14px; font-size: 10.5px; text-transform: uppercase; letter-spacing: .07em;
        color: #64748b; font-weight: 700; border-bottom: 1px solid var(--border);
    }}
    tbody td {{ padding: 12px 14px; border-bottom: 1px solid #eff3f9; vertical-align: top; }}
    tbody tr:last-child td {{ border-bottom: none; }}
    tbody tr:nth-child(even) {{ background: #fbfcff; }}
    tbody tr:hover {{ background: #f5f8ff; }}
    .c-id {{ color: #334155; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .user-chip {{ display: inline-block; padding: 2px 8px; border-radius: 6px; background: #e8eefc; color: #1e3a8a; font-size: 11.5px; font-weight: 700; }}
    .time-date {{ font-size: 11px; color: var(--muted); }}
    .time-clock {{ font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 1px; }}
    .risk {{ display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; white-space: nowrap; }}
    .risk-dot {{ width: 6px; height: 6px; border-radius: 50%; background: currentColor; flex: none; }}
    .risk.high {{ background: #fef2f2; color: #b91c1c; }}
    .risk.mid {{ background: #fffbeb; color: #b45309; }}
    .risk.low {{ background: #f0fdf4; color: #15803d; }}
    .risk.unknown {{ background: #f1f5f9; color: #64748b; }}
    .type-chip {{ display: inline-block; padding: 4px 9px; border-radius: 7px; background: #f8fafc; border: 1px solid var(--border); color: #334155; font-size: 12px; font-weight: 600; }}
    .layer-badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; white-space: nowrap; }}
    .layer-badge::before {{ content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; flex: none; }}
    .l-rule {{ background: #eff6ff; color: #1d4ed8; }}
    .l-ml {{ background: #ecfdf5; color: #047857; }}
    .l-fusion {{ background: #e8f0fe; color: #1d4ed8; }}
    .l-llm {{ background: #f5f3ff; color: #6d28d9; }}
    .l-default {{ background: #f1f5f9; color: #475569; }}
    tbody td.c-content {{ position: relative; padding-right: 76px; }}
    .content-text {{ color: #475569; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }}
    .copy-btn {{
        position: absolute; top: 10px; right: 12px; display: inline-flex; align-items: center; gap: 4px;
        padding: 4px 8px; border-radius: 7px; border: 1px solid var(--border); background: #fff;
        color: var(--muted); font-size: 11px; font-family: inherit; font-weight: 600; cursor: pointer;
        opacity: 0; transform: translateY(-2px); transition: .15s;
    }}
    .copy-btn svg {{ width: 13px; height: 13px; }}
    tbody tr:hover .copy-btn, .copy-btn:focus-visible {{ opacity: 1; transform: none; }}
    .copy-btn:hover {{ color: var(--primary); border-color: #c7d2fe; background: #eaf1fd; }}
    .copy-btn.done {{ opacity: 1; color: #15803d; border-color: #bbf7d0; background: #f0fdf4; }}
    .empty {{ text-align: center; color: #94a3b8; padding: 34px 14px; }}

    .footer {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-top: 18px; font-size: 11.5px; color: #94a3b8; }}

    @media (max-width: 980px) {{
        body {{ padding: 18px 14px 30px; }}
        .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        .card-head {{ align-items: flex-start; }}
        .toolbar {{ width: 100%; }}
        .search {{ flex: 1 1 220px; }}
        .search input {{ width: 100%; }}
        .table-wrap {{ max-height: none; }}
    }}
    @media (max-width: 600px) {{
        .stats {{ grid-template-columns: 1fr; }}
        .topbar {{ align-items: flex-start; flex-direction: column; }}
        .brand h1 {{ font-size: 18px; }}
        .segmented {{ width: 100%; }}
        .chip {{ flex: 1; }}
    }}
    @media (hover: none) {{
        .copy-btn {{ opacity: 1; transform: none; }}
    }}
</style>
</head>
<body>
<div class="shell">
    <header class="topbar" data-component="site-header">
        <div class="brand">
            <div class="brand-mark" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4.5-3 7.6-7 9-4-1.4-7-4.5-7-9V6l7-3z"/><path d="M9 12l2 2 4-4"/></svg>
            </div>
            <div>
                <h1>Anti-Fraud Report Platform</h1>
                <p>Local mock backend · multi-tenant reporting console</p>
            </div>
        </div>
        <div class="top-actions">
            <span class="pill ver">v0.3.0 · Multi-tenant</span>
            <span class="pill live"><span class="pulse"></span>Server online</span>
            <button class="btn ghost" type="button" onclick="location.reload()">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-3-6.7"/><path d="M21 3v6h-6"/></svg>
                Refresh
            </button>
        </div>
    </header>

    <main class="content">
    <section class="stats" data-component="stats-grid">
        <article class="stat s-reports" data-component="stat-card">
            <div class="stat-top">
                <span class="stat-label">Total Reports</span>
                <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/></svg></span>
            </div>
            <div class="stat-value">{total_records:,}</div>
            <div class="stat-foot">Across all tenants</div>
        </article>
        <article class="stat s-logs" data-component="stat-card">
            <div class="stat-top">
                <span class="stat-label">Operation Logs</span>
                <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12h4l3 8 4-16 3 8h4"/></svg></span>
            </div>
            <div class="stat-value">{total_logs:,}</div>
            <div class="stat-foot">Audit trail entries</div>
        </article>
        <article class="stat s-users" data-component="stat-card">
            <div class="stat-top">
                <span class="stat-label">Registered Users</span>
                <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg></span>
            </div>
            <div class="stat-value">{registered_users:,}</div>
            <div class="stat-foot">Authentication database</div>
        </article>
        <article class="stat s-status" data-component="stat-card">
            <div class="stat-top">
                <span class="stat-label">Server Status</span>
                <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2L3 14h7l-1 8 10-12h-7l1-8z"/></svg></span>
            </div>
            <div class="stat-value online"><span class="pulse"></span>Online</div>
            <div class="stat-foot">127.0.0.1:8000</div>
        </article>
    </section>

    <section class="card" data-component="reports-panel">
        <div class="card-head">
            <div>
                <h2>Recent Reports</h2>
                <p>Latest {len(recent_records)} records · newest first</p>
            </div>
            <div class="toolbar" data-component="filter-toolbar">
                <label class="search">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>
                    <input id="searchInput" type="search" placeholder="Search ID, user, type, content…" oninput="applyFilters()" autocomplete="off">
                </label>
                <div class="segmented" role="group" aria-label="Filter by risk">
                    <button class="chip active" type="button" data-risk="all" onclick="setRisk(this, 'all')">All</button>
                    <button class="chip" type="button" data-risk="high" onclick="setRisk(this, 'high')">High</button>
                    <button class="chip" type="button" data-risk="mid" onclick="setRisk(this, 'mid')">Medium</button>
                    <button class="chip" type="button" data-risk="low" onclick="setRisk(this, 'low')">Low</button>
                </div>
            </div>
        </div>
        <div class="table-meta">
            <span><strong id="shownCount">{len(recent_records)}</strong> of {len(recent_records)} recent records</span>
            <span>Newest first · capped at 40 rows</span>
        </div>
        <div class="table-wrap" data-component="report-table">
            <table>
                <colgroup>
                    <col style="width:72px">
                    <col style="width:76px">
                    <col style="width:150px">
                    <col style="width:104px">
                    <col style="width:230px">
                    <col style="width:140px">
                    <col>
                </colgroup>
                <thead>
                    <tr><th>ID</th><th>User</th><th>Time</th><th>Risk</th><th>Fraud Type</th><th>Layer</th><th>Content</th></tr>
                </thead>
                <tbody id="reportBody">
                    {record_rows or '<tr><td colspan="7" class="empty">No records yet.</td></tr>'}
                    <tr id="filterEmpty" style="display:none"><td colspan="7" class="empty">No reports match the current filters.</td></tr>
                </tbody>
            </table>
        </div>
    </section>
    </main>

    <footer class="footer" data-component="site-footer">
        <span>Mock backend · records isolated by <code>X-User-ID</code> · generated {generated_at}</span>
        <span>v0.3.0</span>
    </footer>
</div>
<script>
function applyFilters() {{
    var input = document.getElementById('searchInput');
    var q = (input && input.value ? input.value : '').trim().toLowerCase();
    var active = document.querySelector('.chip.active');
    var risk = active ? active.getAttribute('data-risk') : 'all';
    var rows = document.querySelectorAll('#reportBody tr.report-row');
    var shown = 0;
    for (var i = 0; i < rows.length; i++) {{
        var tr = rows[i];
        var okRisk = risk === 'all' || tr.getAttribute('data-risk') === risk;
        var hay = tr.getAttribute('data-search') || '';
        var okText = !q || hay.indexOf(q) !== -1;
        var show = okRisk && okText;
        tr.style.display = show ? '' : 'none';
        if (show) shown++;
    }}
    var counter = document.getElementById('shownCount');
    if (counter) counter.textContent = shown;
    var empty = document.getElementById('filterEmpty');
    if (empty) empty.style.display = shown === 0 ? '' : 'none';
}}
function setRisk(btn, risk) {{
    var chips = document.querySelectorAll('.chip');
    for (var i = 0; i < chips.length; i++) {{
        chips[i].classList.toggle('active', chips[i] === btn);
    }}
    applyFilters();
}}
function copySms(btn) {{
    var cell = btn.closest('td');
    var node = cell ? cell.querySelector('.content-text') : null;
    if (!node) return;
    var text = node.innerText || node.textContent || '';
    var markDone = function () {{
        var label = btn.querySelector('span');
        btn.classList.add('done');
        if (label) label.textContent = 'Copied';
        setTimeout(function () {{
            btn.classList.remove('done');
            if (label) label.textContent = 'Copy';
        }}, 1500);
    }};
    if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(text).then(markDone).catch(function () {{ legacyCopy(text, markDone); }});
    }} else {{
        legacyCopy(text, markDone);
    }}
}}
function legacyCopy(text, done) {{
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {{ document.execCommand('copy'); done(); }} catch (e) {{}}
    document.body.removeChild(ta);
}}
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    import threading
    import time
    import webbrowser

    # 延迟 2 秒后自动打开浏览器
    def open_browser():
        time.sleep(2)
        webbrowser.open("http://127.0.0.1:8000")

    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
