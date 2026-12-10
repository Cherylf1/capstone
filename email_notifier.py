# -*- coding: utf-8 -*-
"""
邮件通知模块：检测到诈骗短信后，自动发送提醒邮件到用户手机邮箱。
使用 QQ 邮箱 SMTP 服务，完全免费。
"""
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
from datetime import datetime

# ========== 配置（全部从环境变量读取，不要把真实账号写进代码）==========
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.qq.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "465"))  # SSL 端口
SENDER_EMAIL = os.environ.get("SENDER_EMAIL", "")
SENDER_PASSWORD = os.environ.get("SENDER_PASSWORD", "")  # QQ 邮箱 SMTP 授权码
RECEIVER_EMAIL = os.environ.get("RECEIVER_EMAIL", "") or SENDER_EMAIL  # 收件人，留空则发给发件人自己
# ====================================================


def send_fraud_alert(sms_text: str, sender: str = None, risk_level: str = "中",
                      fraud_type: str = "", detect_layer: str = "", risk_score: float = 0):
    """
    发送诈骗短信提醒邮件。

    Args:
        sms_text: 短信内容
        sender: 发送方号码
        risk_level: 风险等级（高/中/低）
        fraud_type: 诈骗类型
        detect_layer: 检测层级（rule_engine/ml_classifier/llm）
        risk_score: 风险评分
    """
    # 发件账号或授权码没配置时直接跳过
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        print("[EmailNotifier] SMTP account or credential not configured (SENDER_EMAIL / SENDER_PASSWORD), skipping email")
        return False

    try:
        # 检测层级双语映射
        layer_map = {
            "rule_engine": "规则引擎（L1） / Rule Engine (L1)",
            "ml_classifier": "机器学习（L2） / ML Classifier (L2)",
            "llm": "大语言模型（L3） / LLM (L3)",
        }
        layer_bilingual = layer_map.get(detect_layer, detect_layer or "未知 / Unknown")

        # 风险等级双语映射
        risk_map = {
            "高": "高 / High",
            "中": "中 / Medium",
            "低": "低 / Low",
            "High": "高 / High",
            "Medium": "中 / Medium",
            "Low": "低 / Low",
        }
        risk_bilingual = risk_map.get(risk_level, risk_level or "未知 / Unknown")

        # 诈骗类型双语映射
        fraud_type_map = {
            "冒充公检法": "冒充公检法 / Impersonating Law Enforcement",
            "中奖诈骗": "中奖诈骗 / Prize Scam",
            "冒充熟人": "冒充熟人 / Impersonating Acquaintance",
            "钓鱼链接": "钓鱼链接 / Phishing Link",
            "冒充客服": "冒充客服 / Impersonating Customer Service",
            "刷单诈骗": "刷单诈骗 / Fake Task Scam",
            "贷款诈骗": "贷款诈骗 / Loan Scam",
            "投资诈骗": "投资诈骗 / Investment Scam",
            "杀猪盘": "杀猪盘 / Pig Butchering Scam",
            "短信轰炸": "短信轰炸 / SMS Bombing",
            "可疑": "可疑 / Suspicious",
            "Suspicious": "可疑 / Suspicious",
            "Impersonating Law Enforcement": "冒充公检法 / Impersonating Law Enforcement",
            "Prize Scam": "中奖诈骗 / Prize Scam",
            "Impersonating Acquaintance": "冒充熟人 / Impersonating Acquaintance",
            "Phishing Link": "钓鱼链接 / Phishing Link",
            "Impersonating Customer Service": "冒充客服 / Impersonating Customer Service",
        }
        fraud_type_bilingual = fraud_type_map.get(fraud_type, fraud_type or "未知 / Unknown")

        # 构建邮件
        msg = MIMEMultipart()
        msg["From"] = f"=?utf-8?b?{__import__("base64").b64encode("反诈系统".encode("utf-8")).decode()}?= <{SENDER_EMAIL}>"
        msg["To"] = Header(RECEIVER_EMAIL, "utf-8")
        msg["Subject"] = Header(f"【反诈提醒/Fraud Alert】风险：{risk_bilingual}", "utf-8")

        # 邮件正文
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        body = f"""
<html>
<body style="font-family: Arial, sans-serif; background-color: #f5f5f5; padding: 20px;">
    <div style="max-width: 600px; margin: 0 auto; background-color: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
        <div style="background-color: #e74c3c; color: white; padding: 20px; text-align: center;">
            <h2 style="margin: 0;">⚠️ 反诈提醒 / Fraud Alert</h2>
            <p style="margin: 5px 0 0 0; opacity: 0.9;">检测到疑似诈骗短信 / Suspicious SMS Detected</p>
        </div>
        <div style="padding: 20px;">
            <table style="width: 100%; border-collapse: collapse;">
                <tr>
                    <td style="padding: 10px; background-color: #f9f9f9; width: 130px; font-weight: bold;">发送方 / Sender</td>
                    <td style="padding: 10px;">{sender or "未知 / Unknown"}</td>
                </tr>
                <tr>
                    <td style="padding: 10px; background-color: #f9f9f9; font-weight: bold;">风险等级 / Risk Level</td>
                    <td style="padding: 10px;"><span style="color: #e74c3c; font-weight: bold;">{risk_bilingual}</span></td>
                </tr>
                <tr>
                    <td style="padding: 10px; background-color: #f9f9f9; font-weight: bold;">诈骗类型 / Fraud Type</td>
                    <td style="padding: 10px;">{fraud_type_bilingual}</td>
                </tr>
                <tr>
                    <td style="padding: 10px; background-color: #f9f9f9; font-weight: bold;">检测层级 / Detection Layer</td>
                    <td style="padding: 10px;">{layer_bilingual}</td>
                </tr>
                <tr>
                    <td style="padding: 10px; background-color: #f9f9f9; font-weight: bold;">风险评分 / Risk Score</td>
                    <td style="padding: 10px;">{risk_score:.1f}</td>
                </tr>
                <tr>
                    <td style="padding: 10px; background-color: #f9f9f9; font-weight: bold;">检测时间 / Detection Time</td>
                    <td style="padding: 10px;">{now}</td>
                </tr>
            </table>
            <div style="margin-top: 20px; padding: 15px; background-color: #fff3cd; border-left: 4px solid #ffc107; border-radius: 4px;">
                <p style="margin: 0 0 10px 0; font-weight: bold;">短信内容 / SMS Content：</p>
                <p style="margin: 0; line-height: 1.6; color: #333;">{sms_text}</p>
            </div>
            <div style="margin-top: 20px; padding: 15px; background-color: #d4edda; border-left: 4px solid #28a745; border-radius: 4px;">
                <p style="margin: 0 0 8px 0; color: #155724;">
                    <strong>安全建议 / Safety Advice：</strong>
                </p>
                <p style="margin: 0 0 5px 0; color: #155724;">
                    中文：请勿点击短信中的链接，请勿透露个人信息或转账。如有疑问，请直接拨打官方客服电话核实。
                </p>
                <p style="margin: 0; color: #155724;">
                    EN: Do NOT click links in the SMS. Do NOT reveal personal info or transfer money. If in doubt, call official customer service directly to verify.
                </p>
            </div>
        </div>
        <div style="background-color: #f9f9f9; padding: 15px; text-align: center; color: #999; font-size: 12px;">
            此邮件由 AI 反诈短信拦截系统自动发送 / This email is auto-sent by AI Anti-Fraud SMS Interception System
        </div>
    </div>
</body>
</html>
"""

        msg.attach(MIMEText(body, "html", "utf-8"))

        # 发送邮件
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())

        print("[EmailNotifier] Alert email sent")
        return True

    except Exception as e:
        print(f"[EmailNotifier] Email delivery failed: {e}")
        return False


if __name__ == "__main__":
    # 测试用
    send_fraud_alert(
        sms_text="【法院通知】您有一张传票未领取，请在24小时内点击链接处理，否则将强制执行。",
        sender="+8613800138000",
        risk_level="高",
        fraud_type="冒充公检法",
        detect_layer="rule_engine",
        risk_score=85.5
    )
