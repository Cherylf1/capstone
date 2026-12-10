# app.py
# AI Anti-Fraud SMS Smart Interception System - 主应用
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional
import io
import requests
import time
from sms_agent import process_sms
from sms_parser import strip_forward_footer
from auth import (
    register_user, login_user, verify_token, check_mysql_available,
    get_user_by_id, get_login_stats
)
from fastapi import Header, HTTPException, Request
from typing import Optional
from fraud_detector import get_system_status

# Windows 控制台编码兜底：避免日志中的 emoji 在 GBK 终端触发 UnicodeEncodeError
import sys as _sys
try:
    _sys.stdout.reconfigure(errors="replace")
    _sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

app = FastAPI(title="AI Anti-Fraud SMS Interception System")

# 挂载静态文件目录（本地 Chart.js，不依赖 CDN）
import os
from fastapi.staticfiles import StaticFiles
_static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.exists(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")

REPORT_SERVER = "http://127.0.0.1:8000"

# 与 sample/label01~04 对应的四类诈骗类型（Fraud Type Distribution 只展示这四类）
FRAUD_TYPE_CATEGORIES = [
    "Impersonating Police",
    "Loan Scam",
    "Impersonating Customer Service",
    "Impersonating Acquaintance",
]


# ========== 请求模型 ==========

class SmsRequest(BaseModel):
    sms_text: str
    sender: Optional[str] = None


# ========== 后端 API ==========

def _run_detection(uid: int, sms_text: str, sender: Optional[str] = None) -> dict:
    """单条检测的统一入口：聚合同一套落库、主动学习与告警逻辑。"""
    # 转发工具（如 SmsForwarder）会在正文末尾追加 SubId/时间等元数据，检测前先剥离
    sms_text = strip_forward_footer(sms_text)
    result = process_sms(sms_text, user_id=uid, sender=sender)
    # 检测为正常时，自动存入 normal_sms 表（用于 Dashboard 统计和评估）
    if not result.get("is_fraud", False):
        try:
            import database as db
            db.add_normal_sms(uid, sms_text, source="detected_normal", category="auto")
        except Exception:
            pass
    # 主动学习：LLM 置信度在 0.4-0.6 之间的模糊样本加入待标注队列
    try:
        conf = result.get("confidence", 0.5)
        ambiguous_layers = ("llm", "ml+llm_fusion", "ml_classifier")
        if result.get("detect_layer") in ambiguous_layers and 0.4 <= conf <= 0.6:
            import database as db
            db.add_pending_label(
                user_id=uid,
                sms_content=sms_text,
                predicted_fraud=result.get("is_fraud", False),
                predicted_type=result.get("fraud_type", ""),
                confidence=conf,
                risk_score=result.get("risk_score", 0),
            )
    except HTTPException:
        raise
    except Exception as e:
        print(f"[ActiveLearning] add_pending_label failed: {e}")
    # 邮件通知：检测到诈骗时自动发送提醒邮件到用户手机
    if result.get("is_fraud", False):
        try:
            from email_notifier import send_fraud_alert
            send_fraud_alert(
                sms_text=sms_text,
                sender=sender,
                risk_level=result.get("risk_level", "中"),
                fraud_type=result.get("fraud_type", ""),
                detect_layer=result.get("detect_layer", ""),
                risk_score=result.get("risk_score", 0),
            )
        except HTTPException:
            raise
        except Exception as e:
            print(f"[EmailNotifier] Alert dispatch error: {e}")
    return result


@app.post("/api/detect")
def detect_sms(req: SmsRequest, authorization: Optional[str] = Header(None)):
    try:
        uid = _get_user_id(authorization)
        result = _run_detection(uid, req.sms_text, req.sender)
        return {"success": True, "data": result}
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}


class ParseFileRequest(BaseModel):
    filename: str
    content: str


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username: str
    password: str


class AvatarRequest(BaseModel):
    avatar: str  # base64 encoded image


class PasswordChangeRequest(BaseModel):
    old_password: str
    new_password: str


@app.post("/api/parse_sms_file")
async def parse_sms_file(req: ParseFileRequest):
    """解析手机短信备份文件（Android XML / iOS / CSV / TXT）"""
    from sms_parser import parse_sms_file
    try:
        results = parse_sms_file(req.content, req.filename)
        # 只提取短信内容列表
        sms_list = [r["content"] for r in results if r["content"]]
        return {
            "success": True,
            "data": {
                "count": len(sms_list),
                "sms_list": sms_list,
                "details": results,
                "source": results[0]["source"] if results else "unknown",
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}


# ========== 认证依赖 ==========
def _get_user_id(authorization: Optional[str] = None) -> int:
    """从 Authorization header 的 JWT 中提取 user_id。
    缺失/无效/过期令牌一律 401，不再回退共享桶 0，避免跨用户数据串用。"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = authorization.split(" ", 1)[1]
    payload = verify_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload["user_id"]


def _auth_headers(authorization: Optional[str] = None) -> dict:
    """生成带 X-User-ID 的请求头，用于调用 mock_report_server"""
    uid = _get_user_id(authorization)
    return {"X-User-ID": str(uid)}


async def get_current_user(authorization: Optional[str] = Header(None)):
    """从 Authorization header 提取并验证 JWT token"""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = authorization.split(" ", 1)[1]
    payload = verify_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload


# ========== 认证端点 ==========
@app.post("/api/register")
async def api_register(req: RegisterRequest):
    """用户注册"""
    if not check_mysql_available():
        return {"success": False, "message": "MySQL service is not available. Please start MySQL and configure auth.py"}
    result = register_user(req.username.strip(), req.email.strip(), req.password)
    return result


@app.post("/api/login")
async def api_login(req: LoginRequest, request: Request):
    """用户登录，返回 JWT token"""
    if not check_mysql_available():
        return {"success": False, "message": "MySQL service is not available. Please start MySQL and configure auth.py"}
    client_ip = request.client.host if request.client else ""
    result = login_user(req.username.strip(), req.password, client_ip)
    return result


@app.get("/api/auth/check")
async def api_auth_check(authorization: Optional[str] = Header(None)):
    """检查当前登录状态"""
    if not authorization or not authorization.startswith("Bearer "):
        return {"authenticated": False}
    token = authorization.split(" ", 1)[1]
    payload = verify_token(token)
    if not payload:
        return {"authenticated": False}
    user = get_user_by_id(payload["user_id"])
    if not user:
        return {"authenticated": False}
    stats = get_login_stats(payload["user_id"])
    return {
        "authenticated": True,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "created_at": str(user["created_at"]) if user["created_at"] else None,
            "last_login": str(user["last_login"]) if user["last_login"] else None,
        },
        "login_stats": stats,
    }


@app.get("/api/mysql/status")
async def api_mysql_status():
    """检查 MySQL 服务状态"""
    return {"available": check_mysql_available()}


@app.post("/api/user/avatar")
async def api_update_avatar(req: AvatarRequest, authorization: Optional[str] = Header(None)):
    """更新用户头像"""
    if not authorization or not authorization.startswith("Bearer "):
        return {"success": False, "message": "Not authenticated"}
    payload = verify_token(authorization.split(" ", 1)[1])
    if not payload:
        return {"success": False, "message": "Invalid token"}
    from auth import update_avatar
    ok = update_avatar(payload["user_id"], req.avatar)
    return {"success": ok, "message": "Avatar updated" if ok else "Update failed"}


@app.post("/api/user/password")
async def api_change_password(req: PasswordChangeRequest, authorization: Optional[str] = Header(None)):
    """修改用户密码"""
    if not authorization or not authorization.startswith("Bearer "):
        return {"success": False, "message": "Not authenticated"}
    payload = verify_token(authorization.split(" ", 1)[1])
    if not payload:
        return {"success": False, "message": "Invalid token"}
    from auth import change_password
    return change_password(payload["user_id"], req.old_password, req.new_password)


@app.get("/api/reports")
def get_reports(authorization: Optional[str] = Header(None)):
    try:
        import database as db
        uid = _get_user_id(authorization)
        rows = db.get_reports(user_id=uid, limit=500)
        return {"success": True, "data": rows}
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.delete("/api/reports")
def clear_reports(authorization: Optional[str] = Header(None)):
    try:
        import database as db
        uid = _get_user_id(authorization)
        db.clear_reports(uid)
        return {"success": True, "message": "All reports cleared."}
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/export/excel")
def export_excel(authorization: Optional[str] = Header(None)):
    try:
        import database as db
        import pandas as pd
        uid = _get_user_id(authorization)
        rows = db.get_reports(uid, limit=10000)
        if not rows:
            return {"success": False, "message": "No data to export"}
        df = pd.DataFrame(rows)
        if "detail_json" in df.columns:
            df = df.drop(columns=["detail_json"])
        output = io.BytesIO()
        df.to_excel(output, index=False, engine="openpyxl")
        output.seek(0)
        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="report_records.xlsx"'}
        )
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}


@app.get("/api/logs")
def get_logs(authorization: Optional[str] = Header(None)):
    try:
        import database as db
        uid = _get_user_id(authorization)
        rows = db.get_logs(uid, limit=500)
        return {"total": len(rows), "data": rows}
    except HTTPException:
        raise
    except Exception as e:
        return {"total": 0, "data": [], "error": str(e)}


@app.get("/api/fraud_types")
def get_fraud_types(authorization: Optional[str] = Header(None)):
    try:
        import database as db
        uid = _get_user_id(authorization)
        rows = db.get_fraud_types(uid)
        return {"data": rows}
    except HTTPException:
        raise
    except Exception as e:
        return {"data": [], "error": str(e)}


@app.post("/api/fraud_types")
def add_fraud_type(body: dict, authorization: Optional[str] = Header(None)):
    try:
        import database as db
        uid = _get_user_id(authorization)
        name = body.get("name", "")
        desc = body.get("description", "")
        db.add_fraud_type(uid, name, desc)
        return {"code": 200, "message": "Added"}
    except HTTPException:
        raise
    except Exception as e:
        return {"code": 500, "message": str(e)}


@app.delete("/api/fraud_types/{name}")
def delete_fraud_type(name: str, authorization: Optional[str] = Header(None)):
    try:
        import database as db
        uid = _get_user_id(authorization)
        db.delete_fraud_type(uid, name)
        return {"code": 200, "message": "Deleted"}
    except HTTPException:
        raise
    except Exception as e:
        return {"code": 500, "message": str(e)}


# ========== 量化评估模块 ==========

EVALUATION_TESTS = [
    # --- 15 Fraud SMS (ground truth: fraud=True) ---
    {"text": "[Public Security Bureau] Urgent notice: You are suspected of being involved in a major money laundering case. Our investigation shows that a bank account under your name (card ending 8888) has received suspicious transfers totaling 380,000 RMB. To avoid immediate arrest and asset seizure, you must transfer all your funds to the designated secure account 6222021234567890 for verification within 2 hours. This is a confidential investigation — do NOT contact anyone or discuss this with family members. Call Officer Zhang at 010-8888-9999 immediately.", "label": True},
    {"text": "[People's Procuratorate] Legal summons notification: You have failed to appear in court for case No.2024-CR-3371 regarding credit card fraud. A warrant for your arrest has been issued. If you do not resolve this within 24 hours, police will be dispatched to your registered address. To settle this out of court, deposit a bail of 15,000 RMB into the procuratorate's temporary account. Contact our legal liaison at 010-6666-7777 for the account details. Do NOT ignore this message.", "label": True},
    {"text": "[Court Enforcement] Your bank account ending 6666 has been flagged in connection with an ongoing criminal investigation. The court has ordered a freeze on all your assets effective immediately. To lift the freeze and prove your innocence, you must cooperate by transferring your balance to the court's supervised verification account. Failure to comply will result in a 5-year prison sentence. Call the duty judge at 010-5555-4444 right now. This message is confidential.", "label": True},
    {"text": "[Congratulations! You Won] Dear lucky customer, your mobile number has been selected in our annual grand prize draw! You have won the first prize: a brand-new iPhone 15 Pro Max (256GB, titanium black) plus a cash bonus of 8,888 RMB. To claim your prize, click the link below and fill in your shipping address and bank account for the cash transfer: http://prize-claim-center.com/winner?id=A88X92. You have 48 hours to claim, otherwise the prize will be forfeited and given to the next winner.", "label": True},
    {"text": "[Lucky Draw Center] Greetings! We are pleased to inform you that you have won the grand prize of 100,000 RMB in our National Day lottery campaign! Your winning ticket number is LD-2024-887766. To process the prize transfer, a processing fee of 5,000 RMB is required (this is standard for prizes over 50,000 RMB per tax regulations). Please pay the fee to account 6222029988776655 within 24 hours, then reply with your payment receipt. Your prize will be transferred within 2 hours after confirmation.", "label": True},
    {"text": "[Part-time Recruitment] Work from home and earn 300-800 RMB per day! We are hiring order-brushing agents for major e-commerce platforms. No experience needed — full training provided. Each task takes 5-10 minutes and pays 20-50 RMB commission. You just need to place orders using our provided funds and leave positive reviews. Add our manager on WeChat: parttime_job888, or scan the QR code to join. Many of our agents earn over 10,000 RMB per month. Flexible hours, work anytime!", "label": True},
    {"text": "[Brushing Task Center] New task available! This is a high-commission mission: you will advance 100 RMB per order and receive 120 RMB back (20% profit). Each day you can complete up to 30 orders, meaning daily income of 600 RMB or more. We guarantee full refund of your advance plus commission within 5 minutes of each completed order. To start, add our task dispatcher on WeChat: brush_agent666 and send 'START'. First 50 applicants get a bonus 100 RMB signup reward.", "label": True},
    {"text": "[Customer Service Center] Dear customer, we regret to inform you that your recent package (tracking SF1234567890) has been lost in transit. We sincerely apologize for the inconvenience. As compensation, we will refund double the item value (up to 500 RMB) to your bank account. Please click the following link to submit your bank card details and ID for the refund: http://cs-refund-claim.com/lost?id=SF1234567890. This offer is valid for 24 hours only.", "label": True},
    {"text": "[Taobao Customer Service] System alert: We detected an abnormality with your recent order #TB2024100888. The merchant has flagged your account for a billing error, and an unauthorized recurring charge of 299 RMB/month has been activated. To cancel this and get a full refund, please click the verification link immediately: http://taobao-account-verify.com/cancel?id=U7766. If you do not cancel within 2 hours, the charge will be processed and non-refundable.", "label": True},
    {"text": "[Instant Loan Approval] Congratulations! Based on your excellent credit profile, you have been pre-approved for a personal loan of up to 200,000 RMB with a daily interest rate as low as 0.01%. No collateral required, no credit check, funds released in as little as 10 minutes. Whether you need money for business, medical bills, or home renovation, we can help. Click here to apply and get your money today: http://fast-loan-approval.com/apply?ref=SMS88. Repayment terms up to 36 months.", "label": True},
    {"text": "[Investment Advisor] Hello, I am Professor Li from the Golden Bull Investment Institute. We have exclusive insider information on an upcoming stock that will surge 300% next week. Our members who followed our last tip earned an average of 85,000 RMB in just 3 days. Join our VIP QQ group (group number: 888777666) to receive daily stock picks and real-time trading signals. The first 100 members get a free one-on-one strategy session. Don't miss this opportunity — spaces are filling fast!", "label": True},
    {"text": "[ICBC Security Alert] Dear customer, our system detected an abnormal login attempt on your online banking account ending 8888 from an unrecognized device in Guangdong at 03:47 AM. For your account security, we have temporarily restricted all transactions. To restore full access and prevent a permanent freeze, you must verify your identity immediately by clicking: http://icbc-secure-verify.com/account?id=END8888. Enter your card number, password, and SMS verification code. This must be done within 1 hour.", "label": True},
    {"text": "[Old Friend] Hey bro, it's me Wang! Sorry to message you from a new number — I lost my old phone yesterday. I'm in a bit of a tight spot right now: my car broke down on the highway and the repair shop is asking for 5,000 RMB upfront, but my wallet is in my other bag at home. Could you transfer 5,000 RMB to this account 6222021122334455? I'll pay you back first thing tomorrow with interest. Really appreciate it, you're a lifesaver!", "label": True},
    {"text": "[Medical Insurance Bureau] Important notification: Your medical insurance card (number BJ-2024-887766) has been deactivated due to a system upgrade failure. All your medical reimbursement privileges have been suspended. If you do not reactivate within 48 hours, you will lose coverage for the entire year and your account balance will be forfeited. To reactivate, call our service hotline at 010-9999-8888 and provide your ID number and bank card for identity verification. Do not delay!", "label": True},
    {"text": "[Points Redemption Center] Dear valued member, your account currently has 108,650 reward points that will EXPIRE and be permanently cleared on October 15th! These points are worth approximately 1,086 RMB in cash value. Don't let them go to waste — redeem them now for cash, gift cards, or premium merchandise. Click here to redeem before it's too late: http://points-expire-redeem.com/convert?uid=M887766. After expiry, no recovery will be possible under any circumstances.", "label": True},
    # --- 15 Normal SMS (ground truth: fraud=False) ---
    {"text": "[SF Express] Hello, your package (tracking number SF1528839201) has arrived at the community pickup station located at No.88, Building 3, Luming Community. Your pickup code is 8-2-301. The station is open daily from 8:00 AM to 9:00 PM. Please pick up your parcel within 3 days to avoid return. If you have any questions, call the station at 0577-8888-1234. Thank you for using SF Express!", "label": False},
    {"text": "[ZTO Express] Your parcel (tracking ZTO7766554433) has been delivered to the front desk of your residential compound. The pickup code is 1-2-305. Please collect it at your earliest convenience. The parcel contains items from your recent Taobao order. If you did not make this purchase or have any concerns, please contact our customer service at 95311. We appreciate your business and wish you a pleasant day.", "label": False},
    {"text": "[YTO Express] Delivery confirmation: Your package (tracking YTO8899001122) has been successfully signed for at 14:32 today. The recipient was the building's front desk staff. We hope your items arrived in good condition! If you have not received your package or there is any damage, please contact our support team within 24 hours at 95554. Thank you for choosing YTO Express — we look forward to serving you again soon.", "label": False},
    {"text": "[Yunda Express] Shipment update: Your express parcel (tracking YD5566778899) is currently out for delivery in your area. The courier assigned to your route is Mr. Chen, and you can reach him directly at 138-0011-2233 if you need to arrange a specific delivery time. Estimated delivery window is between 2:00 PM and 5:00 PM today. Please ensure someone is available to receive the package. Thank you for using Yunda Express.", "label": False},
    {"text": "[ICBC] Account notification: Your savings account ending 8888 received a credit of 5,000.00 RMB at 09:15 AM on October 1st. This transaction is labeled as 'salary deposit' from your employer. Your current account balance is now 12,345.67 RMB. If you did not expect this deposit or have questions about your account, please visit your nearest ICBC branch or call our 24-hour hotline at 95588. Thank you for banking with ICBC.", "label": False},
    {"text": "[China Construction Bank] Transaction alert: Your debit card ending 6666 was used for a purchase of 328.50 RMB at Hema Fresh Supermarket at 18:42 on October 2nd. Your remaining account balance is 8,900.00 RMB. If you do not recognize this transaction, please contact our fraud prevention team immediately at 95533 to report it. You can also manage your transaction alerts and security settings through our mobile banking app.", "label": False},
    {"text": "[China Merchants Bank] Your credit card statement for the September billing cycle is now available. The total amount due is 2,350.00 RMB, with a minimum payment of 235.00 RMB. The payment due date is October 15th. Your statement includes purchases at various merchants including dining, transportation, and online shopping. You can view the full itemized statement and make payments through the CMB mobile app or by calling 95555. Timely payment helps maintain your good credit score.", "label": False},
    {"text": "[China Mobile] Monthly usage summary for September: You have used 58.00 RMB of your monthly plan fee, with remaining data balance of 2.3 GB and 120 free minutes. Your current plan (58 RMB/month) will auto-renew on October 1st. You can check real-time usage, purchase additional data packs, or change your plan by replying to this message or through the China Mobile app. Thank you for being a valued China Mobile customer.", "label": False},
    {"text": "[China Unicom] Balance reminder: Your prepaid account currently has a balance of 35.60 RMB. Based on your average monthly usage of approximately 45 RMB, your balance may be insufficient to cover the next billing cycle. To avoid service interruption, please recharge your account at your earliest convenience. You can top up through the China Unicom app, online banking, or any authorized retail store. We appreciate your continued support.", "label": False},
    {"text": "[China Telecom] Broadband renewal confirmation: Your home broadband service (account number WZ-2023-887766) has been successfully renewed for another 12 months. The new service period runs from October 1st, 2024 to September 30th, 2025. Your monthly rate remains at 99 RMB/month with 500 Mbps download speed. If you experience any connectivity issues, please call our technical support at 10000. Thank you for choosing China Telecom.", "label": False},
    {"text": "[WeChat Verification] You are currently attempting to log in to your WeChat account from a new device. Your verification code is 888888. This code will expire in 5 minutes. Please enter it on the login screen to complete the verification process. For your account security, never share this code with anyone, including people claiming to be WeChat customer service. If you did not initiate this login, please change your password immediately.", "label": False},
    {"text": "[Alipay] Identity verification code: 666666. You are performing an identity verification operation on your Alipay account. This code is valid for 10 minutes. Alipay staff will never ask you for this code. Please do not disclose it to anyone to protect your account and funds. If you did not request this verification, please check your recent account activity in the Alipay app and contact customer service at 95188 if you notice anything suspicious.", "label": False},
    {"text": "[Meeting Reminder] This is a friendly reminder that the weekly project meeting is scheduled for tomorrow (Wednesday) at 10:00 AM in Meeting Room 3 on the 3rd floor. The agenda includes: Q4 progress review, sprint planning for the next two weeks, and discussion of the upcoming client demo. Please bring your laptop and any relevant project documents. If you cannot attend, please notify the project manager in advance. See you there!", "label": False},
    {"text": "[Calendar Reminder] Your dental appointment is confirmed for October 15th at 2:00 PM at Bright Smile Dental Clinic, located on the 5th floor of the Medical Building at No.120 Renmin Road. Dr. Wang will perform your routine check-up and cleaning. Please arrive 10 minutes early to complete any necessary paperwork. If you need to reschedule, call the clinic at 0577-8877-6655 at least 24 hours in advance. We look forward to seeing you!", "label": False},
    {"text": "[Mom] Hi sweetie, are you coming home for dinner this weekend? I bought fresh pork belly from the market this morning and I'm planning to make your favorite braised pork (hongshao rou). Also got some hairy crabs since they're in season now. Let me know what time you'll arrive and if there's anything else you'd like me to cook. Your dad keeps asking when you'll visit. Drive safe if you're coming!", "label": False},
]


class EvaluateRequest(BaseModel):
    mode: str = "full"


def _detect_with_mode(sms_text, mode, user_id=0, sender=None):
    from fraud_detector import detect_fraud, _run_rule_engine, _run_llm_detector, compute_dynamic_risk_score, FraudResult
    import fraud_detector as fd
    if mode == "full":
        return detect_fraud(sms_text, user_id=user_id, sender=sender)
    if mode == "rule_only":
        rr = _run_rule_engine(sms_text)
        if rr:
            ri = compute_dynamic_risk_score(rr.get("keyword_hits",0), rr.get("regex_weight",0), 0.7, rr["is_fraud"], sms_text, user_id=user_id)
            rr.update({"risk_score": ri["risk_score"], "risk_level": ri["risk_level"], "dimension_breakdown": ri["dimension_breakdown"], "confidence": 0.7})
            return FraudResult(rr)
        return FraudResult({"is_fraud": False, "fraud_type": "Unknown", "reason": "rule_only: no match", "risk_level": "低", "risk_score": 0, "dimension_breakdown": {}, "confidence": 0.5, "detect_layer": "rule_engine"})
    if mode == "llm_only":
        return _run_llm_detector(sms_text, user_id=user_id)
    if mode == "no_rag":
        orig = fd.RAG_AVAILABLE
        try:
            fd.RAG_AVAILABLE = False
            return detect_fraud(sms_text, user_id=user_id, sender=sender)
        finally:
            fd.RAG_AVAILABLE = orig
    if mode == "no_robust":
        orig = fd.robust_normalize
        try:
            fd.robust_normalize = lambda x: x
            return detect_fraud(sms_text, user_id=user_id, sender=sender)
        finally:
            fd.robust_normalize = orig
    if mode == "no_historical":
        orig = fd._compute_historical_match
        try:
            fd._compute_historical_match = lambda x, uid=0: (0.0, "")
            return detect_fraud(sms_text, user_id=user_id, sender=sender)
        finally:
            fd._compute_historical_match = orig
    return detect_fraud(sms_text, user_id=user_id, sender=sender)


@app.post("/api/evaluate")
def run_evaluation(req: EvaluateRequest = EvaluateRequest(), authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    mode = req.mode or "full"
    import database as db

    # 动态从数据库读取全部样本：诈骗（report_records）+ 正常（normal_sms）
    eval_cases = []
    # 诈骗样本：所有举报记录
    fraud_records = db.get_reports(uid, limit=5000)
    for r in fraud_records:
        if r.get("sms_content"):
            eval_cases.append({"text": r["sms_content"], "label": True, "source": "db_fraud"})
    # 正常样本：normal_sms 表
    normal_records = db.get_normal_sms(uid, limit=5000)
    for r in normal_records:
        if r.get("sms_content"):
            eval_cases.append({"text": r["sms_content"], "label": False, "source": "db_normal"})

    fraud_count = sum(1 for c in eval_cases if c["label"])
    normal_count = sum(1 for c in eval_cases if not c["label"])
    total = len(eval_cases)

    if total == 0:
        return {"success": False, "message": "No samples in database. Add fraud reports or normal samples first."}

    correct = 0
    false_positive = 0
    false_negative = 0
    total_time = 0.0
    layer_stats = {"rule_engine": 0, "llm": 0}
    fraud_scores = []
    normal_scores = []

    for case in eval_cases:
        t0 = time.time()
        result = _detect_with_mode(case["text"], mode, user_id=uid)
        elapsed = time.time() - t0
        total_time += elapsed

        if result.is_fraud == case["label"]:
            correct += 1
        elif case["label"] is False and result.is_fraud:
            false_positive += 1
        elif case["label"] is True and not result.is_fraud:
            false_negative += 1

        layer = result.detect_layer if result.detect_layer in layer_stats else "rule_engine"
        layer_stats[layer] = layer_stats.get(layer, 0) + 1

        if case["label"]:
            fraud_scores.append(result.risk_score)
        else:
            normal_scores.append(result.risk_score)

    accuracy = round(correct / total * 100, 1) if total else 0
    fp_rate = round(false_positive / total * 100, 1) if total else 0
    fn_rate = round(false_negative / total * 100, 1) if total else 0
    avg_time = round(total_time / total, 3) if total else 0
    avg_fraud_score = round(sum(fraud_scores) / len(fraud_scores), 1) if fraud_scores else 0
    avg_normal_score = round(sum(normal_scores) / len(normal_scores), 1) if normal_scores else 0

    return {
        "success": True,
        "data": {
            "total": total,
            "fraud_count": fraud_count,
            "normal_count": normal_count,
            "correct": correct,
            "accuracy": accuracy,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "fp_rate": fp_rate,
            "fn_rate": fn_rate,
            "avg_response_time": avg_time,
            "layer_stats": layer_stats,
            "avg_fraud_risk_score": avg_fraud_score,
            "avg_normal_risk_score": avg_normal_score,
            "mode": mode,
        }
    }


# ========== 主动学习：待标注样本管理 ==========

class LabelRequest(BaseModel):
    user_label: bool  # True=诈骗, False=正常
    feedback: str = ""  # false_positive / false_negative / correct


@app.get("/api/pending_labels")
async def get_pending_labels(authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    labels = db.get_pending_labels(user_id=uid, only_unlabeled=True, limit=100)
    stats = db.get_label_stats(user_id=uid)
    return {"success": True, "data": labels, "stats": stats}


@app.post("/api/pending_labels/{label_id}/label")
async def label_pending(label_id: int, req: LabelRequest, authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    suggestion = ""
    if req.feedback == "false_positive":
        suggestion = "建议降低相关关键词权重或加入白名单"
    elif req.feedback == "false_negative":
        suggestion = "建议新增关键词或正则规则"
    db.label_pending(user_id=uid, label_id=label_id, user_label=req.user_label, feedback=req.feedback, rule_suggestion=suggestion)
    return {"success": True, "message": "Label saved.", "suggestion": suggestion}


class RobustnessRequest(BaseModel):
    sms_text: str


@app.post("/api/robustness_demo")
async def robustness_demo(req: RobustnessRequest, authorization: Optional[str] = Header(None)):
    """对抗鲁棒性演示：六种混淆变换下规则层/ML 层的判定对照（不调用 LLM）"""
    try:
        import robustness_demo as rd
        data = rd.run_demo(req.sms_text)
        return {"success": True, "data": data}
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}


class FeedbackRequest(BaseModel):
    sms_text: str
    predicted_fraud: bool = False
    feedback: str = "correct"  # correct / false_positive / false_negative


@app.post("/api/feedback")
async def submit_feedback(req: FeedbackRequest, authorization: Optional[str] = Header(None)):
    """用户对单条检测结果的人工反馈，写入日志并进入主动学习标注池"""
    uid = _get_user_id(authorization)
    import database as db
    db.add_log(uid, "user_feedback", f"feedback={req.feedback}, sms={req.sms_text[:60]}", "success")
    if req.feedback in ("false_positive", "false_negative"):
        label_id = db.add_pending_label(
            user_id=uid,
            sms_content=req.sms_text,
            predicted_fraud=req.predicted_fraud,
            predicted_type="",
            confidence=0.5,
            risk_score=0,
        )
        db.label_pending(uid, label_id, user_label=(req.feedback == "false_negative"),
                         feedback=req.feedback)
    return {"success": True, "message": "Feedback recorded."}


_ROBUSTNESS_SAMPLE_CACHE = {"csv_pool": None, "last": None}


def _csv_rule_hit_pool() -> list[str]:
    """兜底样本池：内置数据集中规则层可命中的短信（无举报记录时使用）"""
    import csv
    import os
    from fraud_detector import _run_rule_engine
    pool = _ROBUSTNESS_SAMPLE_CACHE["csv_pool"]
    if pool is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample", "label01-last.csv")
        pool = []
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                text = (row.get("content") or "").strip()
                if text and (_run_rule_engine(text) or {}).get("is_fraud"):
                    pool.append(text)
        _ROBUSTNESS_SAMPLE_CACHE["csv_pool"] = pool
    return pool


@app.get("/api/robustness_demo/sample")
def robustness_sample(rule_only: int = 1, authorization: Optional[str] = Header(None)):
    """从当前用户的举报记录中随机抽取测试样本。

    rule_only=1（默认）优先只取规则层能命中的记录，保证规则/ML 对照有效；
    该用户没有规则命中记录时自动退化为全部举报记录；
    rule_only=0 则直接从全部举报记录中随机。
    没有任何举报记录时，退回内置数据集中的规则命中样本。
    """
    import random
    uid = _get_user_id(authorization)
    pool = []
    try:
        import database as db
        reports = db.get_reports(uid, limit=5000)
        texts, seen = [], set()
        for r in reports:
            text = (r.get("sms_content") or "").strip()
            if text and text not in seen:
                seen.add(text)
                texts.append(text)
        if texts and rule_only:
            from fraud_detector import _run_rule_engine
            pool = [t for t in texts if (_run_rule_engine(t) or {}).get("is_fraud")]
        if not pool:
            pool = texts
        if not pool:
            pool = _csv_rule_hit_pool()
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "message": str(e)}
    if not pool:
        return {"success": False, "message": "No sample available"}
    last = _ROBUSTNESS_SAMPLE_CACHE.get("last")
    candidates = [t for t in pool if t != last] if len(pool) > 1 else pool
    text = random.choice(candidates or pool)
    _ROBUSTNESS_SAMPLE_CACHE["last"] = text
    return {"success": True, "data": {"sms_text": text}}


@app.get("/api/label_stats")
async def get_label_stats(authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    return {"success": True, "data": db.get_label_stats(user_id=uid)}


@app.post("/api/pending_labels/seed_demo")
async def seed_pending_demo(authorization: Optional[str] = Header(None)):
    """播种演示用的待标注样本（答辩演示，重复调用不会重复写入）"""
    uid = _get_user_id(authorization)
    import database as db
    added = db.seed_demo_pending_labels(user_id=uid)
    return {"success": True, "added": added, "message": f"Seeded {added} demo samples."}


# ========== 正常短信样本管理（独立表，不出现在举报平台） ==========

class NormalSmsRequest(BaseModel):
    sms_content: str
    category: str = "general"


@app.get("/api/normal_sms")
async def list_normal_sms(authorization: Optional[str] = Header(None),
                          limit: int = 100, offset: int = 0,
                          keyword: str = None, category: str = None):
    uid = _get_user_id(authorization)
    import database as db
    items = db.get_normal_sms(uid, limit=limit, offset=offset, keyword=keyword, category=category)
    total = db.count_normal_sms(uid, category=category)
    return {"success": True, "data": items, "total": total}


@app.post("/api/normal_sms")
async def add_normal_sms(req: NormalSmsRequest, authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    sms_id = db.add_normal_sms(uid, req.sms_content, source="manual", category=req.category)
    return {"success": True, "id": sms_id, "message": "Normal SMS sample added."}


@app.delete("/api/normal_sms/{sms_id}")
async def delete_normal_sms(sms_id: int, authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    ok = db.delete_normal_sms(uid, sms_id)
    return {"success": ok, "message": "Deleted." if ok else "Not found."}


@app.post("/api/normal_sms/init_default")
async def init_default_normal(authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    count = db.init_default_normal_sms(user_id=uid)
    return {"success": True, "initialized": count, "message": f"Initialized {count} default samples."}


# ========== Dashboard 统计 ==========

@app.get("/api/dashboard/stats")
async def dashboard_stats(authorization: Optional[str] = Header(None)):
    uid = _get_user_id(authorization)
    import database as db
    reports = db.get_reports(uid, limit=5000)
    normal_count = db.count_detected_normal_sms(uid)
    high = sum(1 for r in reports if r.get("risk_level") == "高")
    mid = sum(1 for r in reports if r.get("risk_level") == "中")
    low = sum(1 for r in reports if r.get("risk_level") == "低")
    types = set(
        r.get("fraud_type") for r in reports
        if r.get("fraud_type") in FRAUD_TYPE_CATEGORIES
    )
    today = __import__("datetime").date.today().isoformat()
    today_count = sum(1 for r in reports if (r.get("report_time") or "").startswith(today))
    return {
        "success": True,
        "data": {
            "total_reports": len(reports),
            "high_risk": high,
            "fraud_types": len(types),
            "reports_today": today_count,
            "risk_distribution": {"高": high, "中": mid, "低": low, "normal": normal_count},
            "normal_samples": normal_count,
        }
    }


# ========== 系统状态 / 离线模式 / 隐私保护 ==========

@app.get("/api/status")
async def api_status():
    """返回系统运行状态：离线模式、Ollama可用性、隐私保护状态"""
    return {"success": True, "data": get_system_status()}


@app.get("/api/trends")
async def api_trends(days: int = 30, authorization: Optional[str] = Header(None)):
    """返回趋势数据（按用户隔离）"""
    uid = _get_user_id(authorization)
    import database as db
    return {"success": True, "data": db.get_trend_data(user_id=uid, days=days)}


# ========== 前端页面 ==========

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzMiAzMiI+PHJlY3Qgd2lkdGg9IjMyIiBoZWlnaHQ9IjMyIiByeD0iNyIgZmlsbD0iIzFlM2E4YSIvPjxwYXRoIGQ9Ik0xNiA1bDggM3Y4YzAgNS0zLjQgOC42LTggMTAtNC42LTEuNC04LTUtOC0xMFY4bDgtM3oiIGZpbGw9IiNmZmZmZmYiLz48cGF0aCBkPSJNMTEuOCAxNi4ybDIuOSAyLjkgNS42LTYiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzFlM2E4YSIgc3Ryb2tlLXdpZHRoPSIyLjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjwvc3ZnPg==">
<title>AI Anti-Fraud SMS Interception System</title>
<script src="/static/chart.min.js"></script>
<style>
:root {
    --primary: #1e3a8a;
    --primary-light: #3b82f6;
    --danger: #dc2626;
    --success: #16a34a;
    --warning: #d97706;
    --bg: #f0f2f5;
    --card: #ffffff;
    --text: #1e293b;
    --text-secondary: #64748b;
    --border: #e2e8f0;
    --radius: 12px;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
}

/* ===== 顶部导航 ===== */
.navbar {
    background: #fff;
    border-bottom: 1px solid var(--border);
    box-shadow: 0 1px 3px rgba(0,0,0,.04);
    position: sticky; top: 0; z-index: 100;
}
.nav-inner {
    max-width: 1400px; margin: 0 auto; padding: 8px 24px;
    min-height: 60px; display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 8px 12px;
}
.nav-logo { font-size: 16px; font-weight: 700; color: var(--primary); display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.nav-menu { display: flex; gap: 2px; flex-wrap: wrap; }
.nav-item {
    padding: 7px 11px; border-radius: 8px; cursor: pointer;
    font-size: 13px; color: var(--text-secondary); transition: all .2s; font-weight: 500; white-space: nowrap;
}
.nav-item:hover { background: #f1f5f9; color: var(--primary); }
.nav-item.active { background: var(--primary); color: #fff; }
.privacy-badge {
    display: flex; align-items: center; gap: 6px;
    padding: 6px 14px; border-radius: 20px;
    background: #ecfdf5; border: 1px solid #a7f3d0;
    font-size: 12px; font-weight: 600; color: #059669;
    cursor: help; transition: all .2s;
}
.privacy-badge.offline {
    background: #fffbeb; border-color: #fde68a; color: #b45309;
}
.privacy-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #10b981; animation: pulse 2s infinite;
}
.privacy-badge.offline .privacy-dot { background: #f59e0b; }
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

.container { max-width: 1400px; margin: 0 auto; padding: 24px; }
.page { display: none; }
.page.active { display: block; }

/* ===== 卡片与统计 ===== */
.card {
    background: var(--card); border-radius: var(--radius); padding: 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,.05); margin-bottom: 20px;
}
.card-title {
    font-size: 15px; font-weight: 700; color: var(--primary);
    margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 8px;
}
.stats-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 16px; margin-bottom: 20px; }
.stat-card {
    background: #fff; border-radius: var(--radius); padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,.05); border-left: 4px solid var(--primary);
}
.stat-card.danger { border-left-color: var(--danger); }
.stat-card.success { border-left-color: var(--success); }
.stat-card.warning { border-left-color: var(--warning); }
.stat-card.purple { border-left-color: #0f766e; }
.stat-label { font-size: 12px; color: var(--text-secondary); margin-bottom: 6px; }
.stat-value { font-size: 26px; font-weight: 800; color: var(--primary); }
.stat-card.danger .stat-value { color: var(--danger); }
.stat-card.success .stat-value { color: var(--success); }
.stat-card.warning .stat-value { color: var(--warning); }
.stat-card.purple .stat-value { color: #0f766e; }
.stat-sub { font-size: 11px; color: #94a3b8; margin-top: 4px; }

/* ===== 图表 ===== */
.charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }

/* ===== 表单 ===== */
textarea, input[type=text], select {
    width: 100%; padding: 12px; border: 1.5px solid var(--border);
    border-radius: 8px; font-size: 14px; color: var(--text);
    font-family: inherit; transition: border-color .2s; outline: none;
}
textarea:focus, input:focus, select:focus { border-color: var(--primary); }
textarea { min-height: 120px; resize: vertical; margin-bottom: 12px; }
.btn {
    padding: 10px 20px; border: none; border-radius: 8px;
    font-size: 14px; font-weight: 600; cursor: pointer; transition: all .2s;
    display: inline-flex; align-items: center; gap: 6px;
}
.btn-primary { background: var(--primary); color: #fff; }
.btn-primary:hover { background: #1e40af; }
.btn-primary:disabled { background: #94a3b8; cursor: not-allowed; }
.btn-danger { background: var(--danger); color: #fff; }
.btn-danger:hover { background: #b91c1c; }
.btn-success { background: var(--success); color: #fff; }
.btn-outline { background: #fff; color: var(--primary); border: 1.5px solid var(--primary); }
.btn-outline:hover { background: #eff6ff; }
.btn-sm { padding: 6px 14px; font-size: 13px; }

.examples { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 8px; }
.example-tag {
    padding: 4px 12px; background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 20px; font-size: 12px; color: var(--primary); cursor: pointer; transition: all .2s;
}
.example-tag:hover { background: #dbeafe; }

/* ===== 加载 ===== */
.loading { display: none; text-align: center; padding: 30px; color: var(--text-secondary); }
.spinner {
    display: inline-block; width: 22px; height: 22px;
    border: 3px solid #f0f0f0; border-top: 3px solid var(--primary);
    border-radius: 50%; animation: spin 1s linear infinite; margin-right: 8px; vertical-align: middle;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* ===== 结果 ===== */
.result-header { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; padding-bottom: 14px; border-bottom: 1px solid var(--border); }
.result-icon {
    width: 44px; height: 44px; border-radius: 50%; display: flex;
    align-items: center; justify-content: center; font-size: 22px; background: #fef2f2;
}
.result-icon.safe { background: #f0fdf4; }
.result-title { font-size: 17px; font-weight: 700; color: var(--danger); }
.result-title.safe { color: var(--success); }
.result-item { margin-bottom: 8px; line-height: 1.6; display: flex; font-size: 14px; }
.result-item label { color: var(--text-secondary); min-width: 90px; flex-shrink: 0; font-weight: 500; }
.risk-tag { display: inline-block; padding: 2px 10px; border-radius: 4px; font-size: 12px; font-weight: 600; color: #fff; }
.risk-high { background: var(--danger); }
.risk-mid { background: var(--warning); }
.risk-low { background: var(--success); }
.layer-badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 11px; font-weight: 600; background: #ccfbf1; color: #0f766e;
}
.logs {
    margin-top: 14px; padding: 12px; border-top: 1px solid var(--border);
    font-size: 12px; color: var(--text-secondary);
    font-family: Consolas, "Courier New", monospace;
    background: #fafafa; border-radius: 8px;
}
.logs div { margin-bottom: 3px; }

/* ===== 动态风险评分仪表 ===== */
.risk-score-section { display: flex; gap: 24px; align-items: center; margin: 14px 0; padding: 14px; background: #f8fafc; border-radius: 10px; flex-wrap: wrap; }
.risk-gauge-wrap { text-align: center; flex-shrink: 0; }
.risk-gauge { width: 90px; height: 90px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin: 0 auto 6px; }
.risk-gauge-inner { width: 68px; height: 68px; border-radius: 50%; background: #fff; display: flex; align-items: center; justify-content: center; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }
.risk-gauge-inner span { font-size: 18px; font-weight: 800; }
.risk-gauge-label { font-size: 11px; color: var(--text-secondary); font-weight: 500; }
.btn-danger { background: #ef4444; color: #fff; }
.btn-danger:hover { background: #dc2626; }
.btn-warning { background: #f59e0b; color: #fff; }
.btn-warning:hover { background: #d97706; }
.dimension-breakdown { flex: 1; min-width: 200px; }
.dim-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; }
.dim-label { font-size: 12px; color: var(--text-secondary); min-width: 120px; flex-shrink: 0; }
.dim-bar { flex: 1; height: 14px; background: #e5e7eb; border-radius: 7px; overflow: hidden; }
.dim-fill { height: 100%; border-radius: 7px; transition: width 0.5s ease; }
.dim-val { font-size: 11px; font-weight: 600; color: var(--text-secondary); min-width: 40px; text-align: right; }

/* ===== 表格 ===== */
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; padding: 10px; background: #f8fafc; color: var(--text-secondary); font-weight: 600; border-bottom: 1px solid var(--border); }
td { padding: 10px; border-bottom: 1px solid #f1f5f9; color: var(--text); }
tr:hover { background: #f8fafc; }
.empty { text-align: center; color: #cbd5e1; padding: 40px; }
.filter-bar { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; align-items: center; }
.filter-bar input, .filter-bar select { width: auto; flex: 1; min-width: 180px; }

/* ===== 分页 ===== */
.pagination { display: flex; justify-content: center; align-items: center; gap: 6px; margin-top: 14px; flex-wrap: wrap; }
.page-btn {
    padding: 6px 12px; border: 1px solid var(--border); background: #fff;
    border-radius: 6px; cursor: pointer; font-size: 13px; color: var(--text-secondary);
}
.page-btn:hover:not(:disabled) { border-color: var(--primary); color: var(--primary); }
.page-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.page-btn:disabled { opacity: .4; cursor: not-allowed; }
.page-info { font-size: 13px; color: var(--text-secondary); }

/* ===== 批量检测 ===== */
.upload-zone {
    border: 2px dashed #cbd5e1; border-radius: var(--radius);
    padding: 40px; text-align: center; cursor: pointer; transition: all .2s; margin-bottom: 16px;
}
.upload-zone:hover, .upload-zone.dragover { border-color: var(--primary); background: #eff6ff; }
.upload-zone p { color: var(--text-secondary); margin-top: 8px; font-size: 14px; }
.upload-zone .icon { font-size: 40px; }
.batch-summary { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
.batch-stat { background: #f8fafc; border-radius: 8px; padding: 14px; text-align: center; }
.batch-stat .num { font-size: 24px; font-weight: 800; }
.batch-stat .lbl { font-size: 12px; color: var(--text-secondary); margin-top: 4px; }

/* ===== 系统管理 ===== */
.type-manager { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
.type-tag {
    padding: 6px 14px; background: #eff6ff; color: var(--primary);
    border-radius: 20px; font-size: 13px; border: 1px solid #bfdbfe;
    display: inline-flex; align-items: center; gap: 6px;
}
.type-tag .del { cursor: pointer; color: var(--danger); font-weight: bold; }
.type-tag .del:hover { opacity: .7; }
.logs-table { max-height: 500px; overflow-y: auto; }

/* ===== Toast ===== */
.toast {
    position: fixed; top: 80px; right: 24px; padding: 14px 20px;
    background: #fff; border-radius: 10px; box-shadow: 0 4px 20px rgba(0,0,0,.12);
    display: flex; align-items: center; gap: 10px; font-size: 14px;
    z-index: 9999; transform: translateX(400px); transition: transform .35s ease;
    border-left: 4px solid var(--success);
}
.toast.show { transform: translateX(0); }
.toast.error { border-left-color: var(--danger); }
.toast.info { border-left-color: var(--primary); }
.toast-icon {
    width: 24px; height: 24px; border-radius: 50%; background: var(--success);
    color: #fff; display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: bold;
}
.toast.error .toast-icon { background: var(--danger); }
.toast.info .toast-icon { background: var(--primary); }

@media (max-width: 1000px) {
    .stats-grid { grid-template-columns: repeat(2, 1fr); }
    .charts-grid { grid-template-columns: 1fr; }
    .batch-summary { grid-template-columns: repeat(2, 1fr); }
}
/* ========== 登录/注册页面（玻璃拟态风格） ========== */
.auth-page {
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #0c1222 0%, #1a1f3a 40%, #0d1b2a 100%);
    position: relative;
    overflow: hidden;
    padding: 20px;
}
/* 背景装饰光斑 */
.auth-page::before {
    content: '';
    position: absolute;
    width: 600px; height: 600px;
    background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%);
    top: -200px; left: -150px;
    border-radius: 50%;
    animation: float 8s ease-in-out infinite;
}
.auth-page::after {
    content: '';
    position: absolute;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(139,92,246,0.12) 0%, transparent 70%);
    bottom: -150px; right: -100px;
    border-radius: 50%;
    animation: float 10s ease-in-out infinite reverse;
}
@keyframes float {
    0%, 100% { transform: translate(0, 0); }
    50% { transform: translate(30px, -20px); }
}
.auth-card {
    background: rgba(30, 41, 59, 0.6);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 44px 40px;
    width: 100%;
    max-width: 440px;
    box-shadow: 0 25px 80px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.1);
    position: relative;
    z-index: 1;
    animation: slideUp 0.5s ease-out;
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}
.auth-logo {
    text-align: center;
    font-size: 42px;
    margin-bottom: 12px;
    filter: drop-shadow(0 4px 12px rgba(59,130,246,0.4));
}
.auth-title {
    text-align: center;
    font-size: 24px;
    font-weight: 800;
    background: linear-gradient(135deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 6px;
}
.auth-subtitle {
    text-align: center;
    font-size: 13px;
    color: #94a3b8;
    margin-bottom: 28px;
}
.auth-tabs {
    display: flex;
    margin-bottom: 26px;
    background: rgba(15,23,42,0.6);
    border-radius: 10px;
    padding: 4px;
    border: 1px solid rgba(255,255,255,0.06);
}
.auth-tab {
    flex: 1;
    text-align: center;
    padding: 11px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    color: #94a3b8;
    transition: all 0.25s ease;
}
.auth-tab.active {
    background: linear-gradient(135deg, #1d4ed8, #1e3a8a);
    color: white;
    box-shadow: 0 4px 14px rgba(59,130,246,0.4);
}
.auth-form-group { margin-bottom: 18px; }
.auth-label {
    display: block;
    font-size: 12px;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 7px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.auth-input {
    width: 100%;
    padding: 13px 16px;
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    background: rgba(15,23,42,0.5);
    color: #f1f5f9;
    font-size: 14px;
    box-sizing: border-box;
    transition: all 0.25s ease;
}
.auth-input:focus {
    outline: none;
    border-color: #3b82f6;
    background: rgba(15,23,42,0.8);
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15);
}
.auth-input::placeholder { color: #475569; }
.auth-btn {
    width: 100%;
    padding: 14px;
    background: linear-gradient(135deg, #1d4ed8, #1e3a8a);
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 15px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.25s ease;
    margin-top: 10px;
    letter-spacing: 0.3px;
}
.auth-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 24px rgba(59,130,246,0.4);
}
.auth-btn:active { transform: translateY(0); }
.auth-btn:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
.auth-error {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.25);
    color: #fca5a5;
    padding: 11px 14px;
    border-radius: 10px;
    font-size: 13px;
    margin-bottom: 16px;
    display: none;
    animation: shake 0.4s ease;
}
@keyframes shake {
    0%, 100% { transform: translateX(0); }
    25% { transform: translateX(-5px); }
    75% { transform: translateX(5px); }
}
.auth-success {
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.25);
    color: #6ee7b7;
    padding: 11px 14px;
    border-radius: 10px;
    font-size: 13px;
    margin-bottom: 16px;
    display: none;
}
.auth-footer {
    text-align: center;
    margin-top: 22px;
    font-size: 11px;
    color: #64748b;
}
.auth-mysql-status {
    text-align: center;
    font-size: 11px;
    margin-top: 14px;
    padding: 7px;
    border-radius: 8px;
    font-weight: 500;
}
.auth-mysql-status.ok { color: #6ee7b7; background: rgba(16,185,129,0.08); }
.auth-mysql-status.err { color: #fca5a5; background: rgba(239,68,68,0.08); }

/* ========== 导航栏用户头像下拉 ========== */
.nav-user {
    position: relative;
    display: flex;
    align-items: center;
    gap: 10px;
    margin-left: 14px;
    cursor: pointer;
}
.nav-avatar {
    width: 34px; height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #1d4ed8, #0f766e);
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-weight: 700;
    font-size: 14px;
    border: 2px solid rgba(255,255,255,0.15);
    overflow: hidden;
    flex-shrink: 0;
}
.nav-avatar img { width: 100%; height: 100%; object-fit: cover; }
.nav-username {
    font-size: 13px;
    color: #cbd5e1;
    font-weight: 500;
}
.nav-dropdown {
    position: absolute;
    top: 48px;
    right: 0;
    background: rgba(30,41,59,0.95);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 8px;
    min-width: 180px;
    box-shadow: 0 12px 40px rgba(0,0,0,0.4);
    display: none;
    z-index: 1000;
}
.nav-dropdown.show { display: block; animation: fadeIn 0.2s ease; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(-5px); } to { opacity: 1; transform: translateY(0); } }
.nav-dropdown-item {
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 13px;
    color: #cbd5e1;
    cursor: pointer;
    transition: all 0.15s;
    display: flex;
    align-items: center;
    gap: 10px;
}
.nav-dropdown-item:hover { background: rgba(59,130,246,0.15); color: #60a5fa; }
.nav-dropdown-item.logout { color: #f87171; }
.nav-dropdown-item.logout:hover { background: rgba(239,68,68,0.1); }
.nav-dropdown-divider { height: 1px; background: rgba(255,255,255,0.08); margin: 6px 0; }

/* ===== 工作台通用 ===== */
.page-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.page-desc { color: var(--text-secondary); font-size: 13px; line-height: 1.7; margin-bottom: 16px; }
.input-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.input-row input[type=text] { flex: 1; min-width: 220px; }
.sub-title { font-size: 12px; font-weight: 700; color: var(--text-secondary); margin: 18px 0 8px; text-transform: uppercase; letter-spacing: .05em; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; }
.pill-ok { background: #dcfce7; color: #15803d; }
.pill-warn { background: #fef3c7; color: #b45309; }
.pill-bad { background: #fee2e2; color: #b91c1c; }
.pill-muted { background: #f1f5f9; color: #64748b; }
.info-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 12px 0; }
.info-box { background: #f8fafc; border-radius: 8px; padding: 12px; border-left: 3px solid var(--primary); }
.info-box .k { font-size: 11px; color: var(--text-secondary); margin-bottom: 4px; text-transform: uppercase; letter-spacing: .04em; }
.info-box .v { font-size: 14px; font-weight: 700; }
.rule-list { display: flex; flex-wrap: wrap; gap: 6px; }
.rule-chip { background: #eef4ff; color: #1e40af; border: 1px solid #c7d2fe; border-radius: 6px; padding: 3px 8px; font-size: 11px; }
.rag-item { background: #f8fafc; border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; font-size: 12px; }
.rag-item .meta { color: var(--text-secondary); margin-bottom: 4px; }

/* ===== 详情抽屉 ===== */
.drawer-backdrop { position: fixed; inset: 0; background: rgba(15,23,42,.45); opacity: 0; pointer-events: none; transition: opacity .2s; z-index: 900; }
.drawer-backdrop.show { opacity: 1; pointer-events: auto; }
.drawer { position: fixed; top: 0; right: 0; height: 100%; width: min(580px, 94vw); background: #fff; box-shadow: -8px 0 30px rgba(15,23,42,.18); transform: translateX(100%); transition: transform .25s ease; z-index: 901; display: flex; flex-direction: column; }
.drawer.show { transform: translateX(0); }
.drawer-head { display: flex; justify-content: space-between; align-items: center; padding: 18px 20px; border-bottom: 1px solid var(--border); }
.drawer-title { font-size: 16px; font-weight: 700; color: var(--text-primary); }
.drawer-close { border: none; background: #f1f5f9; width: 32px; height: 32px; border-radius: 50%; cursor: pointer; font-size: 15px; color: #64748b; }
.drawer-body { padding: 18px 20px 40px; overflow-y: auto; }
.drawer-body .result-item label { min-width: 110px; }
.drawer-sms { background: #f8fafc; border-radius: 8px; padding: 12px; font-size: 13px; line-height: 1.7; margin-bottom: 12px; white-space: pre-wrap; }

/* ===== 鲁棒性实验 ===== */
.rb-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 14px; }
.rb-card { border: 1px solid var(--border); border-radius: 10px; padding: 14px; background: #fff; }
.rb-card.bad { border-color: #fecaca; background: #fff7f7; }
.rb-card.warn { border-color: #fde68a; background: #fffdf5; }
.rb-card.good { border-color: #bbf7d0; background: #f7fef9; }
.rb-card h4 { font-size: 13px; margin-bottom: 4px; color: var(--text-primary); }
.rb-card .desc { font-size: 11px; color: var(--text-secondary); margin-bottom: 10px; }
.rb-final { font-size: 11px; color: var(--text-secondary); margin: -2px 0 9px; }
.rb-metrics { display: flex; gap: 16px; margin-bottom: 8px; flex-wrap: wrap; }
.rb-metric .k { font-size: 10px; color: var(--text-secondary); }
.rb-metric .v { font-size: 15px; font-weight: 800; }
.rb-transformed { margin-top: 8px; font-size: 11px; color: #475569; background: #f8fafc; border-radius: 6px; padding: 8px; max-height: 110px; overflow: auto; word-break: break-all; white-space: pre-wrap; }

/* ===== 主动学习 ===== */
.pending-item { padding: 14px; background: #f8fafc; border-radius: 10px; border-left: 3px solid #0f766e; margin-bottom: 10px; }
.pending-meta { font-size: 12px; color: var(--text-secondary); margin-bottom: 6px; display: flex; gap: 10px; flex-wrap: wrap; }
.pending-text { font-size: 13px; line-height: 1.65; margin-bottom: 10px; white-space: pre-wrap; }

/* ============================================================
   Visual refresh — unified console look across all pages
   ============================================================ */
:root {
    --bg: #f5f7fb;
    --card: #ffffff;
    --card-border: #e6ebf3;
    --text: #0f172a;
    --text-secondary: #64748b;
    --border: #e6ebf3;
    --radius: 16px;
    --shadow-sm: 0 1px 2px rgba(15,23,42,.04);
    --shadow-md: 0 1px 2px rgba(15,23,42,.04), 0 16px 32px -24px rgba(15,23,42,.32);
}
body {
    background:
        radial-gradient(1100px 420px at 8% -10%, #e8eefc 0%, rgba(232,238,252,0) 60%),
        radial-gradient(900px 420px at 100% 0%, #eef2ff 0%, rgba(238,242,255,0) 55%),
        var(--bg);
    color: var(--text);
}

/* ---------- navigation ---------- */
.navbar {
    background: rgba(255,255,255,.88);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--card-border);
    box-shadow: 0 1px 0 rgba(15,23,42,.02);
}
.nav-inner { min-height: 64px; padding: 10px 24px; gap: 12px 18px; }
.nav-logo { font-size: 15px; font-weight: 700; color: #0f172a; gap: 10px; }
.nav-logo-mark {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
    color: #fff; background: linear-gradient(145deg, #1e3a8a, #1d4ed8);
    box-shadow: 0 8px 16px -10px rgba(30,58,138,.9); flex: none;
}
.nav-logo-mark svg { width: 19px; height: 19px; }
.nav-menu { gap: 4px; background: #f1f5f9; padding: 4px; border-radius: 11px; }
.nav-item {
    padding: 7px 13px; border-radius: 8px; font-size: 12.5px; font-weight: 600;
    color: #64748b; transition: background .15s, color .15s, box-shadow .15s;
}
.nav-item:hover { background: #fff; color: var(--primary); box-shadow: var(--shadow-sm); }
.nav-item.active { background: var(--primary); color: #fff; box-shadow: 0 8px 16px -10px rgba(30,58,138,.9); }
.privacy-badge { background: #ecfdf5; border: 1px solid #bbf7d0; color: #15803d; }
.privacy-badge.offline { background: #fffbeb; border-color: #fde68a; color: #b45309; }
.nav-avatar { border: 2px solid #fff; box-shadow: 0 0 0 1px var(--card-border); }
.nav-username { color: #334155; }

/* ---------- page shell ---------- */
.container { padding: 26px 24px 44px; }
.page.active { animation: pageIn .25s ease; }
@keyframes pageIn { from { opacity: .4; transform: translateY(4px); } to { opacity: 1; transform: none; } }
.page-head { align-items: flex-end; margin-bottom: 18px; }
.page-title { font-size: 22px; font-weight: 800; color: #0f172a; letter-spacing: -.01em; }
.eyebrow { font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: #1d4ed8; margin-bottom: 6px; }

/* ---------- cards ---------- */
.card {
    background: var(--card); border: 1px solid var(--card-border); border-radius: 16px;
    padding: 22px; box-shadow: var(--shadow-md); margin-bottom: 18px;
}
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap; margin-bottom: 16px; }
.card-title {
    border-bottom: none; padding-bottom: 0; margin-bottom: 4px;
    font-size: 15.5px; font-weight: 700; color: #0f172a; letter-spacing: -.01em;
}
.card-sub { font-size: 12px; color: #94a3b8; line-height: 1.6; }
.card-chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
    background: #f1f5f9; border: 1px solid var(--card-border); color: #475569;
    font-size: 11px; font-weight: 600; white-space: nowrap;
}

/* ---------- stat cards ---------- */
.stats-grid { grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; }
.stat-card {
    position: relative; overflow: hidden; border: 1px solid var(--card-border); border-left: 1px solid var(--card-border);
    border-radius: 16px; padding: 18px 18px 16px; box-shadow: var(--shadow-md);
    --tint: #e8eefc; --accent: #1e3a8a; transition: transform .15s ease, box-shadow .15s ease;
}
.stat-card:hover { transform: translateY(-2px); box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 22px 38px -26px rgba(15,23,42,.4); }
.stat-card::after {
    content: ""; position: absolute; width: 116px; height: 116px; border-radius: 50%;
    background: var(--tint); opacity: .8; right: -34px; top: -42px;
}
.stat-card.danger { --tint: #fee2e2; --accent: #b91c1c; }
.stat-card.success { --tint: #dcfce7; --accent: #15803d; }
.stat-card.warning { --tint: #ffedd5; --accent: #c2410c; }
.stat-card.purple { --tint: #ede9fe; --accent: #6d28d9; }
.stat-top { position: relative; z-index: 1; display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
.stat-label { font-size: 11px; letter-spacing: .06em; text-transform: uppercase; font-weight: 700; color: #64748b; margin: 0; }
.stat-icon {
    width: 32px; height: 32px; border-radius: 9px; display: grid; place-items: center;
    background: #fff; color: var(--accent); border: 1px solid var(--card-border);
    box-shadow: var(--shadow-sm); flex: none;
}
.stat-icon svg { width: 16px; height: 16px; }
.stat-value {
    position: relative; z-index: 1; font-size: 30px; font-weight: 800; letter-spacing: -.02em;
    color: var(--accent); margin: 8px 0 2px; font-variant-numeric: tabular-nums;
}
.stat-card.danger .stat-value { color: var(--accent); }
.stat-card.success .stat-value { color: var(--accent); }
.stat-card.warning .stat-value { color: var(--accent); }
.stat-card.purple .stat-value { color: var(--accent); }
.stat-sub { position: relative; z-index: 1; font-size: 11px; color: #94a3b8; margin-top: 2px; }

/* ---------- charts ---------- */
.charts-grid { grid-template-columns: 1.12fr 1fr; gap: 16px; }
.chart-box { position: relative; height: 300px; margin-top: 6px; }

/* ---------- buttons & forms ---------- */
.btn { border-radius: 10px; font-size: 13px; padding: 10px 18px; box-shadow: var(--shadow-sm); }
.btn-primary { background: linear-gradient(145deg, #1e3a8a, #1d4ed8); }
.btn-primary:hover { background: linear-gradient(145deg, #1c347c, #1a45c2); box-shadow: 0 10px 20px -12px rgba(30,58,138,.9); }
.btn-primary:disabled { background: #94a3b8; }
.btn-outline { border: 1px solid #c7d2fe; background: #fff; color: #1e3a8a; }
.btn-outline:hover { background: #eef4ff; }
.btn-sm { padding: 7px 13px; font-size: 12px; }
.btn-danger { background: linear-gradient(145deg, #ef4444, #b91c1c); }
.btn-danger:hover { background: linear-gradient(145deg, #dc2626, #991b1b); }
.btn-success { background: linear-gradient(145deg, #22c55e, #15803d); }
.btn-success:hover { background: linear-gradient(145deg, #16a34a, #166534); }
textarea, input[type=text], input[type=password], select {
    border: 1.5px solid #dfe6f1; border-radius: 10px; background: #fff;
}
textarea:focus, input:focus, select:focus { border-color: #3b82f6; box-shadow: 0 0 0 3px rgba(59,130,246,.12); }
textarea { min-height: 150px; margin-bottom: 14px; line-height: 1.7; }
.input-row { gap: 10px; }

/* ---------- info, chips, tables ---------- */
.info-box { background: #f8fafc; border: 1px solid var(--card-border); border-left: 3px solid var(--primary); border-radius: 10px; padding: 13px; }
.rule-chip { background: #eef4ff; color: #1e40af; border: 1px solid #dbe6fe; border-radius: 6px; }
.rag-item { background: #f8fafc; border: 1px solid var(--card-border); }
th { padding: 11px 12px; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; background: #f8fafc; border-bottom: 1px solid var(--card-border); }
td { padding: 12px; border-bottom: 1px solid #f1f5f9; }
tr:hover { background: #f8faff; }
.empty { color: #94a3b8; }

/* ---------- robustness ---------- */
.rb-card { border-radius: 14px; padding: 16px; box-shadow: var(--shadow-sm); }
.rb-card h4 { font-size: 13.5px; }
.rb-card.bad { border-color: #fecaca; background: #fffafa; }
.rb-card.warn { border-color: #fde68a; background: #fffdf6; }
.rb-card.good { border-color: #bbf7d0; background: #f8fefb; }
.rb-transformed { background: #f8fafc; border: 1px solid var(--card-border); border-radius: 8px; }

/* ---------- active learning ---------- */
.pending-item {
    background: #fff; border: 1px solid var(--card-border); border-left: 3px solid #0f766e;
    border-radius: 12px; padding: 16px; box-shadow: var(--shadow-sm);
}
.pending-meta { align-items: center; gap: 8px 14px; }
.empty-state { text-align: center; padding: 46px 20px; }
.empty-icon {
    width: 56px; height: 56px; border-radius: 16px; background: #eef4ff; color: #1d4ed8;
    display: grid; place-items: center; margin: 0 auto 14px; border: 1px solid #dbe6fe;
}
.empty-icon svg { width: 26px; height: 26px; }
.empty-state h4 { font-size: 14.5px; color: #334155; margin-bottom: 6px; }
.empty-state p { font-size: 12.5px; color: #94a3b8; line-height: 1.7; max-width: 380px; margin: 0 auto; }

/* ---------- settings ---------- */
.settings-grid { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: 16px; align-items: start; }
.settings-grid .card { margin-bottom: 0; height: 100%; }
.profile-row { display: flex; gap: 26px; align-items: flex-start; flex-wrap: wrap; }
.avatar-block { width: 150px; text-align: center; flex: none; }
.settings-avatar {
    width: 110px; height: 110px; border-radius: 50%; margin: 0 auto 14px;
    display: grid; place-items: center; color: #fff; font-size: 38px; font-weight: 700;
    background: linear-gradient(135deg, #1d4ed8, #0f766e);
    border: 4px solid #fff; box-shadow: 0 0 0 1px var(--card-border), 0 18px 32px -22px rgba(59,130,246,.8);
    overflow: hidden;
}
.avatar-block .btn { width: 100%; justify-content: center; margin-top: 6px; }
.avatar-block .btn + .btn { margin-top: 8px; }
.profile-fields { flex: 1; min-width: 230px; display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.field { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
.field label, .field-label {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: .05em; color: #64748b;
}
.field-static {
    min-height: 42px; padding: 11px 13px; border: 1px solid #e8edf5; border-radius: 10px;
    background: #f1f5f9; color: #334155; font-size: 13.5px; line-height: 1.4;
    cursor: default; user-select: text; word-break: break-word;
}
.field-input {
    width: 100%; padding: 11px 13px; border: 1px solid #dfe6f1; border-radius: 10px;
    background: #f8fafc; color: #0f172a; font-size: 13.5px; font-family: inherit;
    transition: border-color .15s, box-shadow .15s, background .15s;
}
.field-input::placeholder { color: #a3aebf; }
.field-input:focus { background: #fff; border-color: #3b82f6; box-shadow: 0 0 0 3px rgba(59,130,246,.12); outline: none; }
.field-input[readonly] { color: #334155; }
#page-settings .auth-label { color: #64748b; }
#page-settings .auth-error { background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; }
#page-settings .auth-success { background: #f0fdf4; border: 1px solid #bbf7d0; color: #15803d; }
#page-settings .btn { width: 100%; justify-content: center; }
.field-hint { font-size: 11.5px; color: #94a3b8; line-height: 1.6; }

/* ---------- toast ---------- */
.toast { border-radius: 12px; box-shadow: 0 18px 40px -24px rgba(15,23,42,.5); }

@media (max-width: 1100px) {
    .settings-grid { grid-template-columns: 1fr; }
    .settings-grid .card { height: auto; }
}
@media (max-width: 1000px) {
    .stats-grid { grid-template-columns: repeat(2, 1fr); }
    .charts-grid { grid-template-columns: 1fr; }
    .batch-summary { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 640px) {
    .container { padding: 18px 14px 32px; }
    .nav-inner { padding: 10px 14px; }
    .nav-menu { width: 100%; overflow-x: auto; }
    .profile-fields { grid-template-columns: 1fr; }
    .chart-box { height: 250px; }
}

</style>
</head>
<body>

<!-- ========== 登录/注册页面（未登录时显示） ========== -->
<div class="auth-page" id="authPage">
    <div class="auth-card">
        <div class="auth-logo">🛡️</div>
        <div class="auth-title">AI Anti-Fraud SMS System</div>
        <div class="auth-subtitle">Secure access powered by bcrypt & JWT authentication</div>
        <div class="auth-tabs">
            <div class="auth-tab active" id="tabLogin" onclick="switchAuthTab('login')">Sign In</div>
            <div class="auth-tab" id="tabRegister" onclick="switchAuthTab('register')">Sign Up</div>
        </div>
        <div class="auth-error" id="authError"></div>
        <div class="auth-success" id="authSuccess"></div>
        <!-- 登录表单 -->
        <form id="loginForm" onsubmit="return doLogin(event)">
            <div class="auth-form-group">
                <label class="auth-label">Username</label>
                <input type="text" class="auth-input" id="loginUsername" placeholder="Enter your username" autocomplete="username">
            </div>
            <div class="auth-form-group">
                <label class="auth-label">Password</label>
                <input type="password" class="auth-input" id="loginPassword" placeholder="Enter your password" autocomplete="current-password">
            </div>
            <button type="submit" class="auth-btn" id="loginBtn">Sign In →</button>
        </form>
        <!-- 注册表单 -->
        <form id="registerForm" style="display:none" onsubmit="return doRegister(event)">
            <div class="auth-form-group">
                <label class="auth-label">Username</label>
                <input type="text" class="auth-input" id="regUsername" placeholder="3-50 chars, letters/numbers/_">
            </div>
            <div class="auth-form-group">
                <label class="auth-label">Email</label>
                <input type="email" class="auth-input" id="regEmail" placeholder="your@email.com">
            </div>
            <div class="auth-form-group">
                <label class="auth-label">Password</label>
                <input type="password" class="auth-input" id="regPassword" placeholder="Min 8 chars: upper + lower + number">
            </div>
            <button type="submit" class="auth-btn" id="registerBtn">Create Account →</button>
        </form>
        <div class="auth-mysql-status" id="mysqlStatus">Checking MySQL...</div>
        <div class="auth-footer">🔒 All data encrypted locally · No external API calls</div>
    </div>
</div>

<!-- 主应用（登录后显示） -->
<div id="mainApp" style="display:none">

<!-- Toast -->
<div class="toast" id="toast">
    <div class="toast-icon" id="toastIcon">✓</div>
    <div id="toastText">Operation successful</div>
</div>

<!-- 顶部导航 -->
<div class="navbar" data-component="site-header">
    <div class="nav-inner">
        <div class="nav-logo">
            <span class="nav-logo-mark" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4.5-3 7.6-7 9-4-1.4-7-4.5-7-9V6l7-3z"/><path d="M9 12l2 2 4-4"/></svg>
            </span>
            AI Anti-Fraud SMS Interception
        </div>
        <div class="nav-menu">
            <div class="nav-item active" data-page="dashboard">Dashboard</div>
            <div class="nav-item" data-page="robustness">Robustness</div>
            <div class="nav-item" data-page="learning">Active Learning</div>
            <div class="nav-item" data-page="reports">Reports</div>
            <div class="nav-item" data-page="settings">Settings</div>
        </div>
        <div class="privacy-badge" id="privacyBadge" title="Inference, retrieval and storage are local. High-risk email alerts use an external SMTP relay.">
            <span class="privacy-dot" id="privacyDot"></span>
            <span id="privacyText">Local Inference</span>
        </div>
        <div class="nav-user" id="navUser" onclick="toggleUserDropdown(event)">
            <div class="nav-avatar" id="navAvatar">U</div>
            <span class="nav-username" id="navUsername"></span>
            <div class="nav-dropdown" id="userDropdown">
                <div class="nav-dropdown-item" onclick="event.stopPropagation(); navigateTo('settings')">
                    Account settings
                </div>
                <div class="nav-dropdown-divider"></div>
                <div class="nav-dropdown-item logout" onclick="event.stopPropagation(); doLogout()">
                    Sign out
                </div>
            </div>
        </div>
    </div>
</div>

<div class="container" data-component="app-shell"><main>

    <!-- ========== 页面1：Dashboard ========== -->
    <div class="page active" id="page-dashboard">
        <div class="page-head">
            <div>
                <div class="eyebrow">Overview</div>
                <h2 class="page-title">Detection Dashboard</h2>
                <p class="page-desc" style="margin:6px 0 0;">A live snapshot of reported SMS, fraud categories and risk distribution.</p>
            </div>
            <span class="card-chip">Local &amp; private · no external calls</span>
        </div>

        <div class="stats-grid" data-component="stats-grid">
            <div class="stat-card" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">Total Reports</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/></svg></span>
                </div>
                <div class="stat-value" id="statTotal">0</div>
                <div class="stat-sub">Across all reporting tenants</div>
            </div>
            <div class="stat-card danger" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">High-Risk SMS</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/></svg></span>
                </div>
                <div class="stat-value" id="statHigh">0</div>
                <div class="stat-sub">Flagged at high risk</div>
            </div>
            <div class="stat-card success" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">Fraud Types</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/></svg></span>
                </div>
                <div class="stat-value" id="statTypes">0</div>
                <div class="stat-sub">Categories seen in records</div>
            </div>
            <div class="stat-card warning" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">Reports Today</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg></span>
                </div>
                <div class="stat-value" id="statToday">0</div>
                <div class="stat-sub">Submitted since midnight</div>
            </div>
        </div>

        <div class="charts-grid" data-component="charts-grid">
            <div class="card" data-component="panel">
                <div class="card-head">
                    <div>
                        <div class="card-title">Fraud Type Distribution</div>
                        <div class="card-sub">Breakdown across the four evaluated fraud categories</div>
                    </div>
                    <span class="card-chip">Donut</span>
                </div>
                <div class="chart-box"><canvas id="typeChart"></canvas></div>
            </div>
            <div class="card" data-component="panel">
                <div class="card-head">
                    <div>
                        <div class="card-title">Risk Level Distribution</div>
                        <div class="card-sub">Fraud reports by risk level, plus normal SMS</div>
                    </div>
                    <span class="card-chip">Bar</span>
                </div>
                <div class="chart-box"><canvas id="riskChart"></canvas></div>
            </div>
        </div>
    </div>

    <!-- ========== 页面：Robustness ========== -->
    <div class="page" id="page-robustness">
        <div class="page-head">
            <div>
                <div class="eyebrow">Evaluation</div>
                <h2 class="page-title">Adversarial Robustness Lab</h2>
                <p class="page-desc" style="margin:6px 0 0;">Apply six obfuscation transforms to the same SMS and see how the deterministic layers hold up.</p>
            </div>
            <span class="card-chip">Rule engine + ML · no LLM</span>
        </div>

        <div class="card" data-component="panel">
            <div class="card-head">
                <div>
                    <div class="card-title">Test sample</div>
                    <div class="card-sub">Paste an SMS, then run the demo. Results are reproducible thanks to a fixed seed.</div>
                </div>
            </div>
            <textarea id="rbInput" rows="5" placeholder="Paste an SMS to test, or load the demo sample..."></textarea>
            <div class="input-row">
                <button class="btn btn-outline" onclick="loadRobustnessSample()">Load demo sample</button>
                <button class="btn btn-primary" id="rbRunBtn" onclick="runRobustness()">Run Robustness Demo</button>
            </div>
        </div>

        <div class="loading" id="rbLoading"><span class="spinner"></span>Transforming and scoring...</div>

        <div class="card" id="rbResults" style="display:none">
            <div class="card-head">
                <div>
                    <div class="card-title">Original vs. Transformed</div>
                    <div class="card-sub">Per-variant verdicts, scores and matched evidence</div>
                </div>
                <span class="card-chip">6 variants</span>
            </div>
            <div class="info-grid" id="rbOriginal"></div>
            <div class="rb-grid" id="rbGrid"></div>
            <p style="font-size:12px;color:var(--text-secondary);margin-top:14px;line-height:1.7;" id="rbNote"></p>
        </div>
    </div>

    <!-- ========== 页面：Active Learning ========== -->
    <div class="page" id="page-learning">
        <div class="page-head">
            <div>
                <div class="eyebrow">Human in the loop</div>
                <h2 class="page-title">Active Learning</h2>
                <p class="page-desc" style="margin:6px 0 0;">Review ambiguous detections and label them to sharpen the rules and models.</p>
            </div>
            <span class="card-chip">Low-confidence queue</span>
        </div>

        <div class="stats-grid" data-component="stats-grid">
            <div class="stat-card" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">Total Queue</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6h16M4 12h16M4 18h10"/></svg></span>
                </div>
                <div class="stat-value" id="alTotal">0</div>
                <div class="stat-sub">Samples collected</div>
            </div>
            <div class="stat-card success" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">Labeled</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg></span>
                </div>
                <div class="stat-value" id="alLabeled">0</div>
                <div class="stat-sub">Reviewed by a human</div>
            </div>
            <div class="stat-card warning" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">Unlabeled</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 3.4 2.3c-.6.3-.9.8-.9 1.5v.4"/><path d="M12 17h.01"/></svg></span>
                </div>
                <div class="stat-value" id="alUnlabeled">0</div>
                <div class="stat-sub">Waiting for review</div>
            </div>
            <div class="stat-card danger" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">False Positives</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M15 9l-6 6M9 9l6 6"/></svg></span>
                </div>
                <div class="stat-value" id="alFP">0</div>
                <div class="stat-sub">Normal flagged as fraud</div>
            </div>
            <div class="stat-card purple" data-component="stat-card">
                <div class="stat-top">
                    <span class="stat-label">False Negatives</span>
                    <span class="stat-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg></span>
                </div>
                <div class="stat-value" id="alFN">0</div>
                <div class="stat-sub">Fraud that slipped through</div>
            </div>
        </div>

        <div class="card" data-component="panel">
            <div class="page-head" style="margin-bottom:16px;">
                <div>
                    <div class="card-title">Pending Label Queue</div>
                    <div class="card-sub">Ambiguous detections are queued automatically. Label them to improve the rules and models.</div>
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;">
                    <button class="btn btn-outline btn-sm" onclick="seedDemoLabels()">Seed demo samples</button>
                    <button class="btn btn-primary btn-sm" onclick="loadPendingLabels()">Refresh</button>
                </div>
            </div>
            <div id="pendingList"></div>
        </div>
    </div>

    <!-- ========== 页面：Reports ========== -->
    <div class="page" id="page-reports">
        <div class="page-head">
            <div>
                <div class="eyebrow">Records</div>
                <h2 class="page-title">Report Records</h2>
                <p class="page-desc" style="margin:6px 0 0;">Search, filter, inspect and export every SMS report in the current tenant.</p>
            </div>
            <span class="card-chip">Tenant scoped</span>
        </div>
        <div class="card" data-component="panel">
            <div class="card-head">
                <div>
                    <div class="card-title">Report Records Management</div>
                    <div class="card-sub">Filtering happens locally; export pulls the full set from the API</div>
                </div>
            </div>
            <div style="display:flex;gap:10px;margin-bottom:14px;flex-wrap:wrap;">
                <input type="text" id="reportSearch" placeholder="Search SMS content..." style="flex:1;min-width:200px;" oninput="applyReportFilters()">
                <select id="reportTypeFilter" style="width:auto;min-width:150px;" onchange="applyReportFilters()">
                    <option value="">All Types</option>
                </select>
                <select id="reportRiskFilter" style="width:auto;min-width:150px;" onchange="applyReportFilters()">
                    <option value="">All Risk Levels</option>
                    <option value="高">High</option>
                    <option value="中">Medium</option>
                    <option value="低">Low</option>
                </select>
                <button class="btn btn-primary" onclick="loadReports()">Refresh</button>
                <button class="btn btn-success" onclick="exportReportExcel()">Export Excel</button>
            </div>
            <div id="reportsTable" class="logs-table"></div>
            <div id="pagination" style="display:flex;gap:6px;margin-top:14px;flex-wrap:wrap;"></div>
        </div>
    </div>

   

    <!-- ========== 页面8：Settings ========== -->
    <div class="page" id="page-settings">
        <div class="page-head">
            <div>
                <div class="eyebrow">Account</div>
                <h2 class="page-title">User Settings</h2>
                <p class="page-desc" style="margin:6px 0 0;">Manage your profile, avatar and password. Credentials stay on this device.</p>
            </div>
            <span class="card-chip">Local account</span>
        </div>

        <div class="settings-grid">
            <!-- Profile -->
            <section class="card" data-component="panel">
                <div class="card-head">
                    <div>
                        <div class="card-title">Profile</div>
                        <div class="card-sub">Details pulled from the local authentication database</div>
                    </div>
                    <span class="card-chip">Read-only</span>
                </div>
                <div class="profile-row">
                    <div class="avatar-block">
                        <div id="settingsAvatar" class="settings-avatar">U</div>
                        <input type="file" id="avatarInput" accept="image/*" style="display:none" onchange="handleAvatarUpload(event)">
                        <button class="btn btn-primary btn-sm" onclick="document.getElementById('avatarInput').click()">Upload avatar</button>
                        <button class="btn btn-outline btn-sm" onclick="resetAvatar()">Reset default</button>
                    </div>
                    <div class="profile-fields">
                        <div class="field">
                            <span class="field-label">Username</span>
                            <div class="field-static" id="settingsUsername">—</div>
                        </div>
                        <div class="field">
                            <span class="field-label">Email</span>
                            <div class="field-static" id="settingsEmail">—</div>
                        </div>
                        <div class="field">
                            <span class="field-label">Member since</span>
                            <div class="field-static" id="settingsCreatedAt">—</div>
                        </div>
                        <div class="field">
                            <span class="field-label">Last login</span>
                            <div class="field-static" id="settingsLastLogin">—</div>
                        </div>
                    </div>
                </div>
            </section>

            <!-- Password -->
            <section class="card" data-component="panel">
                <div class="card-head">
                    <div>
                        <div class="card-title">Change password</div>
                        <div class="card-sub">Use at least 8 characters with upper case, lower case and a number</div>
                    </div>
                </div>
                <div class="field">
                    <label class="auth-label" for="oldPassword">Current password</label>
                    <input type="password" class="field-input" id="oldPassword" placeholder="Enter current password">
                </div>
                <div class="field">
                    <label class="auth-label" for="newPassword">New password</label>
                    <input type="password" class="field-input" id="newPassword" placeholder="Min 8 chars: upper + lower + number">
                </div>
                <div class="field">
                    <label class="auth-label" for="confirmPassword">Confirm new password</label>
                    <input type="password" class="field-input" id="confirmPassword" placeholder="Re-enter new password">
                </div>
                <div class="auth-error" id="pwdError"></div>
                <div class="auth-success" id="pwdSuccess"></div>
                <button class="btn btn-primary" onclick="changePassword()">Update password</button>
            </section>
        </div>
    </div>

</main></div><!-- /container -->

<!-- ========== 检测详情抽屉 ========== -->
<div class="drawer-backdrop" id="detailBackdrop" onclick="closeDetailDrawer()"></div>
<aside class="drawer" id="detailDrawer" aria-hidden="true">
    <div class="drawer-head">
        <div class="drawer-title" id="detailTitle">Detection Detail</div>
        <button class="drawer-close" onclick="closeDetailDrawer()">✕</button>
    </div>
    <div class="drawer-body" id="detailBody"></div>
</aside>

<script>
// ========== 认证管理（提前定义，避免 TDZ）==========
const AUTH_TOKEN_KEY = 'fraud_system_jwt_token';
const AUTH_USER_KEY = 'fraud_system_user';

// ========== 全局状态 ==========
let allRecords = [], currentPage = 1, pageSize = 8;
let typeChart, riskChart;

// 四类诈骗类型（与 sample/label01~04 对应）
const FRAUD_TYPE_CATEGORIES = [
    'Impersonating Police',
    'Loan Scam',
    'Impersonating Customer Service',
    'Impersonating Acquaintance'
];
const FRAUD_TYPE_COLORS = ['#1e3a8a', '#0f766e', '#dc2626', '#475569'];

// 风险等级中文值 → 英文显示
function riskLabel(level) {
    if (level === '高') return 'High';
    if (level === '中') return 'Medium';
    if (level === '低') return 'Low';
    return level || 'Low';
}
function riskClass(level) {
    if (level === '高') return 'risk-high';
    if (level === '中') return 'risk-mid';
    return 'risk-low';
}
function layerLabel(layer) {
    const map = {
        'sender_whitelist': '⚪ Sender Whitelist',
        'rule_engine': '⚡ Rule Engine',
        'rule_engine (offline)': '⚡ Rule Engine (offline)',
        'ml_classifier': '🤖 BERT / ML',
        'ml+llm_fusion': '🔀 ML + LLM Fusion',
        'llm': '🧠 LLM Semantic',
        'pending_label': '🏷️ Pending Label',
        'legacy': '🗄️ Legacy Record',
        'error': '⚠ Error'
    };
    return map[layer] || layer || '—';
}
function escapeHtml(v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function setText(id, v) { const el = document.getElementById(id); if (el) el.innerText = v; }
function setHtml(id, v) { const el = document.getElementById(id); if (el) el.innerHTML = v; }

// ========== Toast ==========
function showToast(msg, type='success') {
    const t = document.getElementById('toast');
    const icon = document.getElementById('toastIcon');
    document.getElementById('toastText').innerText = msg;
    t.className = 'toast ' + type;
    icon.innerText = type === 'success' ? '✓' : (type === 'error' ? '✕' : 'ℹ');
    setTimeout(() => t.classList.add('show'), 10);
    setTimeout(() => t.classList.remove('show'), 3200);
}

// ========== 页面切换 ==========
document.querySelectorAll('.nav-item').forEach(item => {
    item.onclick = () => {
        document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        item.classList.add('active');
        document.getElementById('page-' + item.dataset.page).classList.add('active');
        if (item.dataset.page === 'settings') loadSettings();
    };
});

function switchPage(name) {
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelector('.nav-item[data-page="' + name + '"]').classList.add('active');
    document.getElementById('page-' + name).classList.add('active');
}

// ========== 图表 ==========
function initCharts() {
    Chart.defaults.font.family = '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif';
    Chart.defaults.color = '#64748b';
    typeChart = new Chart(document.getElementById('typeChart').getContext('2d'), {
        type: 'doughnut',
        data: { labels: FRAUD_TYPE_CATEGORIES, datasets: [{ data: [0,0,0,0], backgroundColor: FRAUD_TYPE_COLORS, borderWidth: 3, borderColor: '#ffffff', hoverOffset: 6 }] },
        options: {
            responsive: true, maintainAspectRatio: false, cutout: '62%',
            layout: { padding: 6 },
            onClick: function (evt, elements) {
                if (!elements || !elements.length) return;
                const idx = elements[0].index;
                drillToReports({ type: typeChart.data.labels[idx] });
            },
            onHover: function (evt, elements) {
                if (evt && evt.native && evt.native.target) {
                    evt.native.target.style.cursor = (elements && elements.length) ? 'pointer' : 'default';
                }
            },
            plugins: {
                legend: {
                    position: 'right',
                    labels: { color: '#475569', font: { size: 12 }, usePointStyle: true, pointStyle: 'circle', boxWidth: 8, boxHeight: 8, padding: 16 }
                }
            }
        }
    });
    riskChart = new Chart(document.getElementById('riskChart').getContext('2d'), {
        type: 'bar',
        data: { labels: ['High','Medium','Low'], datasets: [{ label: 'Count', data: [0,0,0], backgroundColor: ['#dc2626','#d97706','#16a34a'], borderRadius: 8, maxBarThickness: 48 }] },
        options: {
            responsive: true, maintainAspectRatio: false,
            onClick: function (evt, elements) {
                if (!elements || !elements.length) return;
                const label = riskChart.data.labels[elements[0].index];
                const riskMap = { 'High': '高', 'Medium': '中', 'Low (Fraud)': '低', 'Low': '低' };
                if (riskMap[label]) {
                    drillToReports({ risk: riskMap[label] });
                } else {
                    showToast('Normal SMS samples are not fraud reports.', 'info');
                }
            },
            onHover: function (evt, elements) {
                if (evt && evt.native && evt.native.target) {
                    evt.native.target.style.cursor = (elements && elements.length) ? 'pointer' : 'default';
                }
            },
            plugins: { legend: { display: false } },
            scales: {
                y: { beginAtZero: true, ticks: { color: '#94a3b8', font: { size: 11 } }, grid: { color: '#eef2f7' }, border: { display: false } },
                x: { ticks: { color: '#64748b', font: { size: 12 } }, grid: { display: false }, border: { display: false } }
            }
        }
    });
}

// 从图表下钻到举报列表：预填类型或风险筛选并立即过滤
function drillToReports(opts) {
    opts = opts || {};
    switchPage('reports');
    const search = document.getElementById('reportSearch');
    if (search) search.value = '';
    const typeSel = document.getElementById('reportTypeFilter');
    const riskSel = document.getElementById('reportRiskFilter');
    if (typeSel && opts.type) {
        let exists = false;
        for (let i = 0; i < typeSel.options.length; i++) {
            if (typeSel.options[i].value === opts.type) { exists = true; break; }
        }
        if (!exists) {
            const opt = document.createElement('option');
            opt.value = opts.type;
            opt.textContent = opts.type;
            typeSel.appendChild(opt);
        }
    }
    if (typeSel) typeSel.value = opts.type || '';
    if (riskSel) riskSel.value = opts.risk || '';
    currentPage = 1;
    applyReportFilters();
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ========== 举报记录 ==========
function loadReports() {
    authFetch('/api/reports').then(r => r.json()).then(data => {
        allRecords = (data.data || []).slice().reverse();
        updateStats(); updateCharts(); updateTypeFilter();
        applyReportFilters();
    }).catch(e => {
        document.getElementById('reportsTable').innerHTML = '<p class="empty" style="color:#dc2626">Load failed: ' + e.message + '</p>';
    });
}

function applyReportFilters() {
    /* 本地过滤：不重新请求后端，避免下拉框被重建后选中值丢失 */
    currentPage = 1;
    renderTable();
}

function loadDashboard() {
    /* 加载 Dashboard 统计数据（含正常样本） */
    authFetch('/api/dashboard/stats')
    .then(r => r.json())
    .then(data => {
        if (!data.success) return;
        const d = data.data;
        document.getElementById('statTotal').innerText = d.total_reports;
        document.getElementById('statHigh').innerText = d.high_risk;
        document.getElementById('statTypes').innerText = d.fraud_types;
        document.getElementById('statToday').innerText = d.reports_today;
        // eval module removed
        // 更新风险分布图（含正常样本）
        if (typeof riskChart !== 'undefined') {
            riskChart.data.labels = ['High', 'Medium', 'Low (Fraud)', 'Normal SMS'];
            riskChart.data.datasets[0].data = [
                d.risk_distribution["高"],
                d.risk_distribution["中"],
                d.risk_distribution["低"],
                d.normal_samples
            ];
            riskChart.data.datasets[0].backgroundColor = ['#dc2626', '#d97706', '#16a34a', '#3b82f6'];
            riskChart.update();
        }
    })
    .catch(e => console.log('Dashboard stats load failed:', e));
}

function updateStats() {
    document.getElementById('statTotal').innerText = allRecords.length;
    document.getElementById('statHigh').innerText = allRecords.filter(r => r.risk_level === '高').length;
    document.getElementById('statTypes').innerText = new Set(
        allRecords.map(r => r.fraud_type).filter(t => FRAUD_TYPE_CATEGORIES.includes(t))
    ).size;
    const today = new Date().toISOString().split('T')[0];
    document.getElementById('statToday').innerText = allRecords.filter(r => (r.report_time||'').startsWith(today)).length;
}

function updateCharts() {
    // Fraud Type Distribution 固定展示四类（与 sample/label01~04 对应）
    const typeMap = {};
    FRAUD_TYPE_CATEGORIES.forEach(t => { typeMap[t] = 0; });
    allRecords.forEach(r => {
        if (Object.prototype.hasOwnProperty.call(typeMap, r.fraud_type)) typeMap[r.fraud_type]++;
    });
    typeChart.data.labels = FRAUD_TYPE_CATEGORIES;
    typeChart.data.datasets[0].data = FRAUD_TYPE_CATEGORIES.map(t => typeMap[t]);
    typeChart.data.datasets[0].backgroundColor = FRAUD_TYPE_COLORS;
    typeChart.update();
    const high = allRecords.filter(r => r.risk_level === '高').length;
    const mid = allRecords.filter(r => r.risk_level === '中').length;
    const low = allRecords.filter(r => r.risk_level === '低').length;
    // 同时获取检测后判定为正常的样本数（与 Dashboard 统计口径一致）
    authFetch('/api/dashboard/stats').then(r => r.json()).then(sd => {
        const normal = (sd && sd.success) ? (sd.data.normal_samples || 0) : 0;
        riskChart.data.labels = ['High', 'Medium', 'Low (Fraud)', 'Normal SMS'];
        riskChart.data.datasets[0].data = [high, mid, low, normal];
        riskChart.data.datasets[0].backgroundColor = ['#dc2626', '#d97706', '#16a34a', '#3b82f6'];
        riskChart.update();
    }).catch(() => {
        riskChart.data.labels = ['High', 'Medium', 'Low'];
        riskChart.data.datasets[0].data = [high, mid, low];
        riskChart.update();
    });
}

function updateTypeFilter() {
    const present = new Set(allRecords.map(r => r.fraud_type).filter(Boolean));
    const types = FRAUD_TYPE_CATEGORIES.filter(t => present.has(t));
    const sel = document.getElementById('reportTypeFilter');
    const previous = sel.value;
    sel.innerHTML = '<option value="">All Types</option>';
    types.forEach(t => { sel.innerHTML += '<option value="'+t+'">'+t+'</option>'; });
    if (previous && types.includes(previous)) sel.value = previous;
}

function renderTable() {
    const kw = document.getElementById('reportSearch').value.toLowerCase();
    const tf = document.getElementById('reportTypeFilter').value;
    const rf = document.getElementById('reportRiskFilter').value;
    let filtered = allRecords.filter(r => {
        if (kw && !(r.sms_content||'').toLowerCase().includes(kw)) return false;
        if (tf && r.fraud_type !== tf) return false;
        if (rf && r.risk_level !== rf) return false;
        return true;
    });
    const total = filtered.length;
    const totalPages = Math.ceil(total / pageSize) || 1;
    if (currentPage > totalPages) currentPage = totalPages;
    const start = (currentPage-1)*pageSize;
    const pageData = filtered.slice(start, start+pageSize);
    const box = document.getElementById('reportsTable');
    if (!pageData.length) { box.innerHTML = '<p class="empty">No matching records</p>'; }
    else {
        let html = '<table><thead><tr><th style="width:50px">ID</th><th style="width:160px">Time</th><th style="width:200px">Fraud Type</th><th style="width:80px">Risk</th><th>Content</th><th style="width:80px;"></th></tr></thead><tbody>';
        pageData.forEach((item, idx) => {
            let c = item.sms_content || '';
            if (c.length > 50) c = c.substring(0,50) + '...';
            html += '<tr><td>'+(start+idx+1)+'</td><td>'+(item.report_time||'-')+'</td><td>'+escapeHtml(item.fraud_type||'-')+'</td><td><span class="risk-tag '+riskClass(item.risk_level)+'">'+riskLabel(item.risk_level)+'</span></td><td title="'+escapeHtml(item.sms_content||'')+'">'+escapeHtml(c)+'</td><td><button class="btn btn-outline btn-sm" onclick="openReportDetail('+item.id+')">View</button></td></tr>';
        });
        html += '</tbody></table>';
        box.innerHTML = html;
    }
    renderPagination(total, totalPages);
}

function renderPagination(total, totalPages) {
    const box = document.getElementById('pagination');
    if (!total) { box.innerHTML = ''; return; }
    let html = '<button class="page-btn" onclick="goPage(1)" '+(currentPage===1?'disabled':'')+'>First</button>';
    html += '<button class="page-btn" onclick="goPage('+(currentPage-1)+')" '+(currentPage===1?'disabled':'')+'>Prev</button>';
    for (let i=1; i<=totalPages; i++) {
        if (i===1 || i===totalPages || (i>=currentPage-1 && i<=currentPage+1)) {
            html += '<button class="page-btn '+(i===currentPage?'active':'')+'" onclick="goPage('+i+')">'+i+'</button>';
        } else if (i===currentPage-2 || i===currentPage+2) {
            html += '<span class="page-info">...</span>';
        }
    }
    html += '<button class="page-btn" onclick="goPage('+(currentPage+1)+')" '+(currentPage===totalPages?'disabled':'')+'>Next</button>';
    html += '<button class="page-btn" onclick="goPage('+totalPages+')" '+(currentPage===totalPages?'disabled':'')+'>Last</button>';
    html += '<span class="page-info">'+total+' records, page '+currentPage+' / '+totalPages+'</span>';
    box.innerHTML = html;
}
function goPage(p) { currentPage = p; renderTable(); }

function exportReportExcel() {
    /* 通过 authFetch 携带 JWT，避免 window.location 丢失登录态导出到错误用户 */
    authFetch('/api/export/excel').then(async r => {
        const ct = r.headers.get('content-type') || '';
        if (ct.includes('application/json')) {
            const d = await r.json();
            throw new Error(d.message || 'No data to export');
        }
        if (!r.ok) throw new Error('HTTP ' + r.status);
        const blob = await r.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'report_records.xlsx';
        a.click();
        URL.revokeObjectURL(url);
        showToast('Report exported', 'success');
    }).catch(e => showToast('Export failed: ' + e.message, 'error'));
}
function clearAllReports() {
    if (!confirm('Clear ALL report records? This cannot be undone.')) return;
    authFetch('/api/reports', { method: 'DELETE' }).then(() => { loadReports(); showToast('All records cleared', 'info'); });
}

// ========== 量化评估 ==========
function runEvaluation() {
    const btn = document.getElementById('evalBtn');
    btn.disabled = true;
    document.getElementById('evalLoading').style.display = 'block';
    document.getElementById('evalResults').style.display = 'none';
    const evalMode = document.getElementById('evalMode') ? document.getElementById('evalMode').value : 'full';
    authFetch('/api/evaluate', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ mode: evalMode }) })
    .then(r => r.json())
    .then(data => {
        if (!data.success) { alert('Evaluation failed: ' + data.message); return; }
        const d = data.data;
        document.getElementById('evalAcc').innerText = d.accuracy + '%';
        document.getElementById('evalFp').innerText = d.fp_rate + '%';
        document.getElementById('evalTime').innerText = d.avg_response_time;
        document.getElementById('evalLayer').innerText = (d.layer_stats.rule_engine||0) + ' / ' + (d.layer_stats.llm||0);
        document.getElementById('evalFraudScore').innerText = d.avg_fraud_risk_score || '—';
        document.getElementById('evalNormalScore').innerText = d.avg_normal_risk_score || '—';
        document.getElementById('statAccuracy').innerText = d.accuracy + '%';
        document.getElementById('evalSub').innerText = d.correct + '/' + d.total + ' correct | FP: ' + d.false_positive + ' FN: ' + d.false_negative;
        document.getElementById('evalResults').style.display = 'block';
        showToast('Evaluation complete: accuracy ' + d.accuracy + '%', 'success');
    })
    .catch(e => alert('Error: ' + e.message))
    .finally(() => { btn.disabled = false; document.getElementById('evalLoading').style.display = 'none'; });
}

// ========== 系统管理：诈骗类型 ==========
function loadFraudTypes() {
    authFetch('/api/fraud_types').then(r => r.json()).then(data => {
        const box = document.getElementById('typeList');
        if (!box) return;
        box.innerHTML = (data.data || []).map(t => {
            return '<span class="type-tag">' + t.name +
                (t.description ? ' <small style="color:#94a3b8">(' + t.description + ')</small>' : '') +
                '</span>';
        }).join('');
    });
}
function addFraudType() {
    const name = document.getElementById('newTypeName').value.trim();
    const desc = document.getElementById('newTypeDesc').value.trim();
    if (!name) { alert('Please enter a type name'); return; }
    authFetch('/api/fraud_types', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ name, description: desc })
    })
    .then(r => r.json())
    .then(data => {
        if (data.code === 200) {
            showToast('Type added: ' + name, 'success');
            document.getElementById('newTypeName').value = '';
            document.getElementById('newTypeDesc').value = '';
            loadFraudTypes();
        } else {
            showToast(data.message || 'Failed to add type', 'error');
        }
    });
}

// ========== 主动学习：加载待标注样本 ==========
function loadPendingLabels() {
    authFetch('/api/pending_labels').then(r => r.json()).then(data => {
        if (!data.success) return;
        const stats = data.stats || {};
        document.getElementById('alTotal').innerText = stats.total || 0;
        document.getElementById('alLabeled').innerText = stats.labeled || 0;
        document.getElementById('alUnlabeled').innerText = stats.unlabeled || 0;
        document.getElementById('alFP').innerText = stats.false_positives || 0;
        document.getElementById('alFN').innerText = stats.false_negatives || 0;

        const list = document.getElementById('pendingList');
        const items = data.data || [];
        window._pendingItems = items;
        if (items.length === 0) {
            list.innerHTML = '<div class="empty-state">' +
                '<div class="empty-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg></div>' +
                '<h4>No pending labels</h4>' +
                '<p>Detect some SMS with low LLM confidence, or seed demo samples, to build a review queue here.</p>' +
                '</div>';
            return;
        }
        list.innerHTML = items.map(item => {
            const pred = item.predicted_fraud ? 'Fraud' : 'Normal';
            const predColor = item.predicted_fraud ? '#ef4444' : '#22c55e';
            return '<div class="pending-item">' +
                '<div class="pending-meta">' +
                '<span style="font-weight:600;color:' + predColor + ';">Predicted: ' + pred + '</span>' +
                '<span>Type: ' + escapeHtml(item.predicted_type || '-') + '</span>' +
                '<span>Confidence: ' + Number(item.confidence || 0).toFixed(2) + '</span>' +
                '<span>Risk: ' + (item.risk_score || 0) + '</span>' +
                '<span>Queued: ' + escapeHtml(item.created_at || '-') + '</span>' +
                '</div>' +
                '<div class="pending-text">' + escapeHtml(item.sms_content || '') + '</div>' +
                '<div style="display:flex;gap:8px;flex-wrap:wrap;">' +
                '<button class="btn btn-danger btn-sm" onclick="labelSample(' + item.id + ', true, \'false_negative\')">Actually fraud</button>' +
                '<button class="btn btn-success btn-sm" onclick="labelSample(' + item.id + ', false, \'false_positive\')">Actually normal</button>' +
                '<button class="btn btn-outline btn-sm" onclick="openPendingDetail(' + item.id + ')">Details</button>' +
                '</div></div>';
        }).join('');
    }).catch(e => {
        document.getElementById('pendingList').innerHTML = '<p class="empty" style="color:#dc2626">Load failed: ' + e.message + '</p>';
    });
}

function labelSample(id, userLabel, feedback) {
    authFetch('/api/pending_labels/' + id + '/label', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ user_label: userLabel, feedback: feedback })
    }).then(r => r.json()).then(data => {
        showToast('Label saved.' + (data.suggestion ? ' Suggestion: ' + data.suggestion : ''), 'success');
        loadPendingLabels();
    }).catch(e => alert('Error: ' + e.message));
}

// ========== 详情抽屉（历史举报 / 待标注样本） ==========
function openDetailDrawer(title, d) {
    setText('detailTitle', title || 'Detection Detail');
    setHtml('detailBody', renderDetail(d));
    document.getElementById('detailBackdrop').classList.add('show');
    document.getElementById('detailDrawer').classList.add('show');
    document.getElementById('detailDrawer').setAttribute('aria-hidden', 'false');
}
function closeDetailDrawer() {
    document.getElementById('detailBackdrop').classList.remove('show');
    document.getElementById('detailDrawer').classList.remove('show');
    document.getElementById('detailDrawer').setAttribute('aria-hidden', 'true');
}
function openReportDetail(id) {
    const row = allRecords.find(r => String(r.id) === String(id));
    if (!row) return;
    let d = {};
    if (row.detail_json) {
        try { d = JSON.parse(row.detail_json) || {}; } catch (e) { d = {}; }
    }
    d.sms_text = row.sms_content;
    d.fraud_type = row.fraud_type || d.fraud_type;
    d.risk_level = row.risk_level || d.risk_level;
    d.risk_score = row.risk_score || 0;
    d.reason = row.detect_reason || d.reason || '';
    d.detect_layer = row.detect_layer || d.detect_layer || 'legacy';
    d.is_fraud = !!(row.fraud_type && !['Normal', 'Unknown', 'Unknown (offline)'].includes(row.fraud_type));
    d.report_time = row.report_time;
    d.report_id = row.id;
    d.source = d.source || 'legacy';
    openDetailDrawer('Report #' + row.id, d);
}
function renderDetail(d) {
    d = d || {};
    const isFraud = !!d.is_fraud;
    const score = Number(d.risk_score || 0);
    const scoreColor = score >= 67 ? '#ef4444' : (score >= 34 ? '#f59e0b' : '#22c55e');
    const dims = d.dimension_breakdown || {};
    const rules = d.matched_rules || [];
    const rags = d.rag_cases || [];
    const sp = d.sender_profile || {};
    const hasDetail = !!(d.matched_rules || d.dimension_breakdown || d.rag_cases || d.ml_probability != null);

    let html = '';
    html += '<div class="result-header" style="margin-bottom:12px;">' +
        '<div class="result-icon' + (isFraud ? '' : ' safe') + '">' + (isFraud ? '!' : '✓') + '</div>' +
        '<div style="flex:1;"><div class="result-title' + (isFraud ? '' : ' safe') + '">' + (isFraud ? 'Fraud SMS' : 'Normal / Released') + '</div>' +
        '<div style="margin-top:4px;"><span class="layer-badge">' + layerLabel(d.detect_layer) + '</span></div></div></div>';

    if (d.sms_text) html += '<div class="drawer-sms">' + escapeHtml(d.sms_text) + '</div>';
    if (d.report_time) html += '<div style="font-size:12px;color:var(--text-secondary);margin-bottom:10px;">Reported at ' + escapeHtml(d.report_time) + '</div>';

    html += '<div class="info-grid">' +
        '<div class="info-box"><div class="k">Fraud Type</div><div class="v">' + escapeHtml(d.fraud_type || '-') + '</div></div>' +
        '<div class="info-box"><div class="k">Risk Level</div><div class="v"><span class="risk-tag ' + riskClass(d.risk_level) + '">' + riskLabel(d.risk_level) + '</span></div></div>' +
        '<div class="info-box"><div class="k">Risk Score</div><div class="v" style="color:' + scoreColor + ';">' + score + ' / 100</div></div>' +
        '<div class="info-box"><div class="k">Detect Layer</div><div class="v" style="font-size:13px;">' + layerLabel(d.detect_layer) + '</div></div>' +
        (d.confidence != null ? '<div class="info-box"><div class="k">Confidence</div><div class="v">' + Number(d.confidence).toFixed(2) + '</div></div>' : '') +
        (d.ml_probability != null ? '<div class="info-box"><div class="k">ML P(fraud)</div><div class="v">' + Number(d.ml_probability).toFixed(4) + '</div></div>' : '') +
        '</div>';

    if (d.reason) {
        html += '<div class="sub-title">Detection Reason</div><div style="font-size:13px;line-height:1.7;color:#334155;">' + escapeHtml(d.reason) + '</div>';
    }

    if (d.dimension_breakdown) {
        const kw = dims.keyword_strength || 0, sem = dims.semantic_confidence || 0, hist = dims.historical_match || 0, snd = dims.sender_risk || 0;
        html += '<div class="sub-title">Risk Dimensions</div>' +
            dimRow('Keyword Strength', kw, 30, '#1e3a8a') +
            dimRow('Semantic Confidence', sem, 25, '#0f766e') +
            dimRow('Historical Match', hist, 20, '#0891b2') +
            dimRow('Sender Risk', snd, 25, '#dc2626');
    }

    if (rules.length) {
        html += '<div class="sub-title">Matched Rules</div><div class="rule-list">' +
            rules.map(r => '<span class="rule-chip">' + escapeHtml(r) + '</span>').join('') + '</div>';
    }

    if (rags.length) {
        html += '<div class="sub-title">Similar Historical Cases (RAG)</div>' + rags.map(r =>
            '<div class="rag-item"><div class="meta">' + escapeHtml(r.fraud_type || 'Unknown') +
            ' · similarity ' + Number(r.similarity || 0).toFixed(2) + '</div>' + escapeHtml(r.sms_content || '') + '</div>'
        ).join('');
    }

    if (sp && sp.type && sp.type !== 'unknown') {
        html += '<div class="sub-title">Sender Profile</div><div style="font-size:13px;line-height:1.7;">' +
            escapeHtml(sp.description || '') + '</div>';
    }

    if (!hasDetail) {
        html += '<div style="margin-top:18px;padding:12px;background:#fffbeb;border-radius:8px;font-size:12px;color:#92400e;">' +
            'This record predates the explainability archive, so only the summary fields above are available. New detections store the full detail payload.</div>';
    }
    return html;
}
function dimRow(label, value, max, color) {
    const pct = Math.min(100, Math.max(0, Number(value || 0) / max * 100));
    return '<div class="dim-row"><div class="dim-label">' + label + '</div>' +
        '<div class="dim-bar"><div class="dim-fill" style="width:' + pct + '%;background:' + color + ';"></div></div>' +
        '<div class="dim-val">' + value + ' / ' + max + '</div></div>';
}

// ========== 对抗鲁棒性演示 ==========
function loadRobustnessSample() {
    authFetch('/api/robustness_demo/sample').then(r => r.json()).then(data => {
        if (!data.success) throw new Error(data.message || 'Load failed');
        document.getElementById('rbInput').value = data.data.sms_text;
        showToast('Demo sample loaded', 'info');
    }).catch(e => showToast('Load failed: ' + e.message, 'error'));
}
function runRobustness() {
    const text = document.getElementById('rbInput').value.trim();
    if (!text) { showToast('Enter or load an SMS first', 'error'); return; }
    const btn = document.getElementById('rbRunBtn');
    btn.disabled = true;
    document.getElementById('rbLoading').style.display = 'block';
    document.getElementById('rbResults').style.display = 'none';
    authFetch('/api/robustness_demo', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ sms_text: text })
    }).then(r => r.json()).then(data => {
        if (!data.success) throw new Error(data.message || 'Demo failed');
        renderRobustness(data.data);
        document.getElementById('rbResults').style.display = 'block';
    }).catch(e => showToast('Robustness demo failed: ' + e.message, 'error'))
    .finally(() => { btn.disabled = false; document.getElementById('rbLoading').style.display = 'none'; });
}
function renderRobustness(d) {
    const o = d.original || {};
    const cascade = a => {
        if (a.rule_triggered) {
            return a.rule_is_fraud
                ? {label: 'Fraud · L1', cls: 'pill-bad', fraud: true}
                : {label: 'Normal · L1', cls: 'pill-ok', fraud: false};
        }
        return a.ml_is_fraud
            ? {label: 'Fraud · L2', cls: 'pill-bad', fraud: true}
            : {label: 'Normal · L2', cls: 'pill-ok', fraud: false};
    };
    const ov = cascade(o);
    const rulePill = o.rule_is_fraud ? '<span class="pill pill-bad">Fraud</span>' : (o.rule_triggered ? '<span class="pill pill-ok">Normal</span>' : '<span class="pill pill-muted">No hit</span>');
    setHtml('rbOriginal',
        '<div class="info-box"><div class="k">Original Rule Verdict</div><div class="v">' + rulePill + '</div></div>' +
        '<div class="info-box"><div class="k">Rule Score</div><div class="v">' + (o.rule_score || 0) + '</div></div>' +
        '<div class="info-box"><div class="k">Matched Rules</div><div class="v">' + (o.matched_rules || []).length + '</div></div>' +
        '<div class="info-box"><div class="k">ML P(fraud)</div><div class="v">' + Number(o.ml_probability || 0).toFixed(4) + '</div></div>' +
        '<div class="info-box"><div class="k">ML Backend</div><div class="v">' + escapeHtml(o.ml_backend || '-') + '</div></div>' +
        '<div class="info-box"><div class="k">Cascade Verdict</div><div class="v"><span class="pill ' + ov.cls + '">' + ov.label + '</span></div></div>'
    );
    const variants = d.variants || [];
    setHtml('rbGrid', variants.map(v => {
        const a = v.analysis || {};
        const ruleLost = o.rule_is_fraud && !a.rule_is_fraud;
        const cv = cascade(a);
        // amber = L1 evaded but the cascade still flags it; red = true end-to-end miss
        const cls = ruleLost ? (cv.fraud ? 'warn' : 'bad') : 'good';
        const vPill = a.rule_is_fraud ? '<span class="pill pill-bad">Fraud</span>' : (a.rule_triggered ? '<span class="pill pill-ok">Normal</span>' : '<span class="pill pill-muted">No hit</span>');
        return '<div class="rb-card ' + cls + '">' +
            '<h4>' + escapeHtml(v.name) + '</h4>' +
            '<div class="desc">' + escapeHtml(v.description || '') + (ruleLost ? ' · <strong style="color:#b91c1c;">rule evasion</strong>' : '') + '</div>' +
            '<div class="rb-final">Cascade verdict: <span class="pill ' + cv.cls + '">' + cv.label + '</span></div>' +
            '<div class="rb-metrics">' +
                '<div class="rb-metric"><div class="k">Rule</div><div class="v">' + vPill + '</div></div>' +
                '<div class="rb-metric"><div class="k">Rule score</div><div class="v">' + (a.rule_score || 0) + '</div></div>' +
                '<div class="rb-metric"><div class="k">ML P(fraud)</div><div class="v">' + Number(a.ml_probability || 0).toFixed(4) + '</div></div>' +
            '</div>' +
            (a.matched_rules && a.matched_rules.length ? '<div class="rule-list">' + a.matched_rules.map(r => '<span class="rule-chip">' + escapeHtml(r) + '</span>').join('') + '</div>' : '') +
            '<div class="rb-transformed">' + escapeHtml(v.text || '') + '</div>' +
        '</div>';
    }).join(''));
    setText('rbNote', d.note || '');
}

// ========== 主动学习扩展 ==========
function openPendingDetail(id) {
    const item = (window._pendingItems || []).find(x => String(x.id) === String(id));
    if (!item) return;
    openDetailDrawer('Pending Sample #' + item.id, {
        sms_text: item.sms_content,
        is_fraud: !!item.predicted_fraud,
        fraud_type: item.predicted_type || 'Unknown',
        risk_level: (item.risk_score || 0) >= 67 ? '高' : ((item.risk_score || 0) >= 34 ? '中' : '低'),
        risk_score: item.risk_score || 0,
        confidence: item.confidence,
        detect_layer: 'pending_label',
        reason: 'Predicted by the detection pipeline and queued for human confirmation (confidence in the ambiguous band).'
    });
}

function seedDemoLabels() {
    authFetch('/api/pending_labels/seed_demo', { method: 'POST' })
        .then(r => r.json())
        .then(data => {
            if (!data.success) throw new Error(data.message || 'Seed failed');
            showToast(data.added + ' demo sample(s) added', 'success');
            loadPendingLabels();
        }).catch(e => showToast('Seed failed: ' + e.message, 'error'));
}

// ========== 认证管理 ==========

function getAuthToken() {
    return localStorage.getItem(AUTH_TOKEN_KEY);
}

function setAuthToken(token) {
    localStorage.setItem(AUTH_TOKEN_KEY, token);
}

function clearAuth() {
    localStorage.removeItem(AUTH_TOKEN_KEY);
    localStorage.removeItem(AUTH_USER_KEY);
}

function forceToLogin() {
    /* 统一返回登录页：清空两份身份存储并刷新页面，避免身份与令牌错配 */
    clearAuth();
    const auth = document.getElementById('authPage');
    const main = document.getElementById('mainApp');
    if (main) main.style.display = 'none';
    if (auth) auth.style.display = 'flex';
    const pwd = document.getElementById('loginPassword');
    if (pwd) pwd.value = '';
}

function authFetch(url, options = {}) {
    /* 带认证 header 的 fetch 封装 */
    const token = getAuthToken();
    if (token) {
        options.headers = options.headers || {};
        options.headers['Authorization'] = 'Bearer ' + token;
    }
    return fetch(url, options).then(resp => {
        if (resp.status === 401) {
            forceToLogin();
            throw new Error('Session expired. Please sign in again.');
        }
        return resp;
    });
}

function switchAuthTab(tab) {
    const loginTab = document.getElementById('tabLogin');
    const regTab = document.getElementById('tabRegister');
    const loginForm = document.getElementById('loginForm');
    const regForm = document.getElementById('registerForm');
    document.getElementById('authError').style.display = 'none';
    document.getElementById('authSuccess').style.display = 'none';
    if (tab === 'login') {
        loginTab.classList.add('active');
        regTab.classList.remove('active');
        loginForm.style.display = 'block';
        regForm.style.display = 'none';
    } else {
        regTab.classList.add('active');
        loginTab.classList.remove('active');
        regForm.style.display = 'block';
        loginForm.style.display = 'none';
    }
}

function showAuthError(msg) {
    const el = document.getElementById('authError');
    el.textContent = msg;
    el.style.display = 'block';
    document.getElementById('authSuccess').style.display = 'none';
}

function showAuthSuccess(msg) {
    const el = document.getElementById('authSuccess');
    el.textContent = msg;
    el.style.display = 'block';
    document.getElementById('authError').style.display = 'none';
}

async function doLogin(event) {
    event.preventDefault();
    const username = document.getElementById('loginUsername').value.trim();
    const password = document.getElementById('loginPassword').value;
    if (!username || !password) {
        showAuthError('Please enter username and password');
        return false;
    }
    const btn = document.getElementById('loginBtn');
    btn.disabled = true;
    btn.textContent = 'Signing in...';
    try {
        const resp = await authFetch('/api/login', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({username, password})
        });
        const data = await resp.json();
        if (data.success) {
            setAuthToken(data.token);
            localStorage.setItem(AUTH_USER_KEY, JSON.stringify(data.user));
            showAuthSuccess('Login successful! Redirecting...');
            setTimeout(() => enterApp(data.user), 800);
        } else {
            showAuthError(data.message || 'Login failed');
        }
    } catch (e) {
        showAuthError('Network error: ' + e.message);
    }
    btn.disabled = false;
    btn.textContent = 'Sign In';
    return false;
}

async function doRegister(event) {
    event.preventDefault();
    const username = document.getElementById('regUsername').value.trim();
    const email = document.getElementById('regEmail').value.trim();
    const password = document.getElementById('regPassword').value;
    if (!username || !email || !password) {
        showAuthError('Please fill in all fields');
        return false;
    }
    const btn = document.getElementById('registerBtn');
    btn.disabled = true;
    btn.textContent = 'Creating account...';
    try {
        const resp = await authFetch('/api/register', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({username, email, password})
        });
        const data = await resp.json();
        if (data.success) {
            showAuthSuccess('Account created! Please sign in.');
            setTimeout(() => switchAuthTab('login'), 1200);
            document.getElementById('loginUsername').value = username;
        } else {
            showAuthError(data.message || 'Registration failed');
        }
    } catch (e) {
        showAuthError('Network error: ' + e.message);
    }
    btn.disabled = false;
    btn.textContent = 'Create Account';
    return false;
}

function doLogout() {
    /* 登出：清空两份身份存储并刷新页面，避免多标签/缓存残留身份 */
    clearAuth();
    window.location.reload();
}

function toggleUserDropdown(event) {
    event.stopPropagation();
    document.getElementById('userDropdown').classList.toggle('show');
}

// 点击其他地方关闭下拉
document.addEventListener('click', function() {
    const dd = document.getElementById('userDropdown');
    if (dd) dd.classList.remove('show');
});

function navigateTo(page) {
    document.getElementById('userDropdown').classList.remove('show');
    // 切换导航
    document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
    const navItem = document.querySelector(`.nav-item[data-page="${page}"]`);
    if (navItem) navItem.classList.add('active');
    // 切换页面
    document.querySelectorAll('.page').forEach(el => el.classList.remove('active'));
    const pageEl = document.getElementById('page-' + page);
    if (pageEl) pageEl.classList.add('active');
    if (page === 'settings') loadSettings();
}

function setAvatar(username, avatarData) {
    /* 设置导航栏和设置页的头像 */
    const initial = username ? username.charAt(0).toUpperCase() : 'U';
    const navAvatar = document.getElementById('navAvatar');
    const settingsAvatar = document.getElementById('settingsAvatar');
    if (avatarData) {
        if (navAvatar) navAvatar.innerHTML = '<img src="' + avatarData + '" alt="avatar">';
        if (settingsAvatar) settingsAvatar.innerHTML = '<img src="' + avatarData + '" style="width:100%;height:100%;object-fit:cover;" alt="avatar">';
    } else {
        if (navAvatar) navAvatar.textContent = initial;
        if (settingsAvatar) settingsAvatar.textContent = initial;
    }
}

function handleAvatarUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) {
        showToast('Image too large (max 2MB)', 'error');
        return;
    }
    const reader = new FileReader();
    reader.onload = async function(e) {
        const base64 = e.target.result;
        // 压缩图片（canvas）
        const img = new Image();
        img.onload = async function() {
            const canvas = document.createElement('canvas');
            const maxSize = 200;
            let w = img.width, h = img.height;
            if (w > h) { if (w > maxSize) { h = h * maxSize / w; w = maxSize; } }
            else { if (h > maxSize) { w = w * maxSize / h; h = maxSize; } }
            canvas.width = w; canvas.height = h;
            canvas.getContext('2d').drawImage(img, 0, 0, w, h);
            const compressed = canvas.toDataURL('image/jpeg', 0.85);
            // 上传到服务器
            try {
                const resp = await authFetch('/api/user/avatar', {
                    method: 'POST', headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({avatar: compressed})
                });
                const data = await resp.json();
                if (data.success) {
                    const user = JSON.parse(localStorage.getItem(AUTH_USER_KEY) || '{}');
                    user.avatar = compressed;
                    localStorage.setItem(AUTH_USER_KEY, JSON.stringify(user));
                    setAvatar(user.username, compressed);
                    showToast('Avatar updated successfully', 'success');
                } else {
                    showToast(data.message || 'Avatar update failed', 'error');
                }
            } catch (err) {
                showToast('Upload failed: ' + err.message, 'error');
            }
        };
        img.src = base64;
    };
    reader.readAsDataURL(file);
}

function resetAvatar() {
    setAvatar(JSON.parse(localStorage.getItem(AUTH_USER_KEY) || '{}').username || 'U', null);
    // 也可以调用 API 清除，这里先本地重置
    showToast('Avatar reset to default', 'info');
}

async function changePassword() {
    const oldPwd = document.getElementById('oldPassword').value;
    const newPwd = document.getElementById('newPassword').value;
    const confirmPwd = document.getElementById('confirmPassword').value;
    const errEl = document.getElementById('pwdError');
    const okEl = document.getElementById('pwdSuccess');
    errEl.style.display = 'none';
    okEl.style.display = 'none';

    if (!oldPwd || !newPwd || !confirmPwd) {
        errEl.textContent = 'Please fill in all password fields';
        errEl.style.display = 'block';
        return;
    }
    if (newPwd !== confirmPwd) {
        errEl.textContent = 'New passwords do not match';
        errEl.style.display = 'block';
        return;
    }
    try {
        const resp = await authFetch('/api/user/password', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({old_password: oldPwd, new_password: newPwd})
        });
        const data = await resp.json();
        if (data.success) {
            okEl.textContent = data.message;
            okEl.style.display = 'block';
            document.getElementById('oldPassword').value = '';
            document.getElementById('newPassword').value = '';
            document.getElementById('confirmPassword').value = '';
        } else {
            errEl.textContent = data.message || 'Password change failed';
            errEl.style.display = 'block';
        }
    } catch (e) {
        errEl.textContent = 'Network error: ' + e.message;
        errEl.style.display = 'block';
    }
}

function setProfileField(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value || '—';
}

async function loadSettings() {
    /* 加载设置页用户信息（只读展示） */
    try {
        const resp = await authFetch('/api/auth/check');
        const data = await resp.json();
        if (data.authenticated) {
            setProfileField('settingsUsername', data.user.username);
            setProfileField('settingsEmail', data.user.email);
            setProfileField('settingsCreatedAt', data.user.created_at ? data.user.created_at.split('T')[0] : '—');
            setProfileField('settingsLastLogin', data.user.last_login ? data.user.last_login.split('T')[0] : '—');
            setAvatar(data.user.username, data.user.avatar);
        } else {
            const cached = JSON.parse(localStorage.getItem(AUTH_USER_KEY) || '{}');
            setProfileField('settingsUsername', cached.username);
            setProfileField('settingsEmail', cached.email);
        }
    } catch (e) {
        console.error('Load settings failed:', e);
    }
}

function enterApp(user) {
    document.getElementById('authPage').style.display = 'none';
    document.getElementById('mainApp').style.display = 'block';
    document.getElementById('navUsername').textContent = user.username;
    setAvatar(user.username, user.avatar);
    setProfileField('settingsUsername', user.username);
    setProfileField('settingsEmail', user.email);
    // 强制以服务端 /api/auth/check 的身份为准覆盖导航栏，避免令牌与缓存用户错配
    authFetch('/api/auth/check').then(r => r.json()).then(data => {
        if (!data || !data.authenticated) return;
        const u = data.user;
        localStorage.setItem(AUTH_USER_KEY, JSON.stringify(u));
        document.getElementById('navUsername').textContent = u.username;
        setAvatar(u.username, u.avatar);
        setProfileField('settingsUsername', u.username);
        setProfileField('settingsEmail', u.email);
    }).catch(e => console.log('Identity sync failed:', e));
    // 初始化主应用所有模块
    initCharts();
    loadDashboard();
    loadReports();
    loadFraudTypes();
    updatePrivacyStatus();
    loadPendingLabels();
    loadSettings();
}

async function checkAuthOnLoad() {
    /* 页面加载时检查登录状态 */
    const token = getAuthToken();
    if (!token) {
        document.getElementById('authPage').style.display = 'flex';
        document.getElementById('mainApp').style.display = 'none';
        checkMysqlStatus();
        return;
    }
    try {
        const resp = await authFetch('/api/auth/check');
        const data = await resp.json();
        if (data.authenticated) {
            enterApp(data.user);
        } else {
            clearAuth();
            document.getElementById('authPage').style.display = 'flex';
            document.getElementById('mainApp').style.display = 'none';
            checkMysqlStatus();
        }
    } catch (e) {
        clearAuth();
        document.getElementById('authPage').style.display = 'flex';
        document.getElementById('mainApp').style.display = 'none';
        checkMysqlStatus();
    }
}

async function checkMysqlStatus() {
    try {
        const resp = await authFetch('/api/mysql/status');
        const data = await resp.json();
        const el = document.getElementById('mysqlStatus');
        if (data.available) {
            el.textContent = '✓ MySQL connected';
            el.className = 'auth-mysql-status ok';
        } else {
            el.textContent = '✗ MySQL unavailable — please start MySQL service';
            el.className = 'auth-mysql-status err';
        }
    } catch (e) {
        document.getElementById('mysqlStatus').textContent = '✗ Cannot reach server';
        document.getElementById('mysqlStatus').className = 'auth-mysql-status err';
    }
}

// ========== 隐私状态 / 离线模式 ==========
function updatePrivacyStatus() {
    authFetch('/api/status').then(r => r.json()).then(data => {
        if (!data.success) return;
        const s = data.data;
        const badge = document.getElementById('privacyBadge');
        const dot = document.getElementById('privacyDot');
        const text = document.getElementById('privacyText');
        if (s.offline_mode) {
            badge.classList.add('offline');
            text.innerText = 'Offline Mode (No LLM)';
            badge.title = 'Ollama LLM is unavailable. Local rules and classifiers remain active; high-risk email alerts still use an external SMTP relay.';
        } else {
            badge.classList.remove('offline');
            text.innerText = 'Local Inference';
            badge.title = 'Inference, retrieval and storage run locally via Ollama ' + s.llm_model + '. High-risk email alerts use an external SMTP relay.';
        }
    }).catch(() => {
        document.getElementById('privacyText').innerText = 'Status Unknown';
    });
}

// ========== 初始化 ==========
window.onload = function() {
    checkAuthOnLoad();
    // 每 30 秒刷新一次隐私状态（登录后生效）
    setInterval(() => {
        if (getAuthToken()) {
            updatePrivacyStatus();
        }
    }, 30000);
};
</script>
</div><!-- /mainApp -->
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    import threading
    import time
    import webbrowser

    # 延迟 2 秒后自动打开浏览器
    def open_browser():
        time.sleep(2)
        webbrowser.open("http://127.0.0.1:8080")

    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=8080)

