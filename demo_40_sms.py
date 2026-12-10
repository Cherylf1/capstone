# -*- coding: utf-8 -*-
"""模拟真实短信检验：40 条（长短混合）→ 三层检测 → 诈骗自动举报 + 邮件提醒。

【演示数据归属】本脚本 UID=1，即指定账号 Cheryl（MySQL user_id=1）。
40 条检验中检出的诈骗举报会写入桶 1，属于演示数据，不是自然接收的短信。
其它账号（Anna/Sally/LIsa）不受影响，保持各自独立的数据基线。
"""
import json, os, random, sys, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import email_notifier
import app as app_module

random.seed(20261123)

# ---------- 40 条短信：16 诈骗（四类各 4 条，短/长各半）+ 24 正常（短/长各半） ----------
fraud = [
    # Impersonating Police
    ("【公安】您涉嫌洗钱，请立即将资金转入安全账户接受审查。", "+8613800138000"),
    ("您有一张法院传票未领取，点击 t.cn/A6kQ2x 查看，否则强制执行。", "008613900112233"),
    ("我是上海市公安局王警官，警号058231。您的招商银行卡涉嫌一起跨境洗钱案，现需对您的资金进行清查。请下载“安全防护”APP并开启屏幕共享，期间不要挂断电话、不要告诉家人，将名下存款转入我们的安全账户，核查无误后24小时内原路退回。", "+8613700123456"),
    ("【检察院通知】您因涉嫌非法集资已被立案，逮捕令已签发。请立即添加办案专员QQ，提供本人银行卡号、密码及短信验证码完成资金公证，否则今日18点前冻结全部账户。", "106900889900"),
    # Loan Scam
    ("无抵押贷款秒批，额度5万，点击 http://dk-loan.xyz/8 领取。", "106900123456"),
    ("您的贷款额度已提升至20万，回复1立即办理，当日放款。", "17012345678"),
    ("【急速放款】恭喜您获得30万低息贷款资格，年化3.6%，无需抵押、不看征信。请点击 http://t.cn/A6loan 下载APP，填写身份证和银行卡信息，先缴纳299元工本费即可提现，额度有限，当天有效。", "+85291234567"),
    ("您好，我们是XX金融客服。检测到您的征信有瑕疵，可以帮您包装流水、修复征信，只需先转5000元保证金到指定账户，审核通过后连同贷款一起返还，名额只剩最后2个。", "106900778899"),
    # Impersonating Customer Service
    ("【顺丰】您的快递丢失，请联系客服理赔。", "106900556677"),
    ("您的订单异常，请添加客服QQ 800123456 办理退款。", "+8613600112233"),
    ("【XX快递】您的包裹在运输途中丢失，可申请双倍理赔。请添加理赔客服QQ，并提供本人银行卡号、开户行和手机收到的短信验证码，核实后3个工作日内到账，逾期视为放弃。", "106900334455"),
    ("【抖音客服】尊敬的用户，您已开通直播会员，今晚将自动扣费800元。如需取消，请按提示向指定账户转账1元验证身份，并告知银行卡号后四位和验证码，否则将持续扣费。", "+8613500998877"),
    # Impersonating Acquaintance
    ("我是你领导，手机没电了，帮我转5000到这个账户，明天还你。", "+8613800138000"),
    ("我换号了，存一下这个新号，有急事找你。", "13800138001"),
    ("老同学，好久不见！我这边出差遇到点急事，卡被冻结了，能不能先帮我周转2万，明天一早就还你。钱转到这个账户就行，别打电话，我在开会不方便接。", "+8613900112233"),
    ("姑妈，我出车祸了，现在在医院急需要手术费，千万别告诉我爸妈。你先把3万转到医生账户，我手机快没电了，晚点再联系你。", "0085261234567"),
]

normal = [
    ("晚上一起吃饭吗？", "13800138002"),
    ("会议改到下午三点，记得带电脑。", "13900139003"),
    ("快递放门口了，谢谢。", "13700137004"),
    ("验证码 483920，5分钟内有效，请勿转发。", "106900112233"),
    ("工资已到账，请查收。", "95588"),
    ("明天降温，注意保暖。", "+8613600136005"),
    ("妈，我到了，别担心。", "13800138006"),
    ("文件发你邮箱了，查收一下。", "13900139007"),
    ("周末加班吗？", "13700137008"),
    ("水费已缴，感谢使用。", "106900998877"),
    ("您尾号1234的账户存入5000元。", "95588"),
    ("航班CA1832已开始值机，请提前90分钟到机场。", "106900667788"),
    ("【中国移动】您本月流量已使用8.2GB，剩余11.8GB。如需办理流量包，请登录官方APP查询，谨防假冒客服索要验证码。", "10086"),
    ("【招商银行】您尾号5678的储蓄卡于11月23日14:32消费人民币128.50元，余额23560.20元。如非本人操作，请拨打95555官方客服核实。", "95555"),
    ("【顺丰速运】您的快件SF1234567890已到达小区驿站，取件码6-3-2018，请于48小时内领取。如有疑问请在官方小程序查询，勿轻信陌生来电。", "106900123123"),
    ("【铁路12306】您购买的11月25日G1234次列车车票已出票成功，北京南站08:15开，请携带有效身份证件提前进站候车。", "106900456456"),
    ("【学校通知】各位家长：本周五下午3点召开家长会，地点在三年级二班教室，请合理安排时间准时参加。如无法到场请提前联系班主任。", "106900789789"),
    ("【物业通知】因市政管网检修，本小区将于11月24日9:00至17:00停水，请提前储水并关好水龙头。给您带来不便，敬请谅解。", "106900321321"),
    ("【保险提醒】您的百万医疗险将于12月1日到期，如需续保请在官方APP操作，保费及保障内容以官方页面为准。", "106900654654"),
    ("【医院预约】您已成功预约11月26日上午9:30内科门诊，请提前15分钟到院签到，携带身份证和医保卡。", "106900987987"),
    ("【政务中心】您提交的居住证办理申请已受理，预计5个工作日办结，可在官方政务平台查询进度，无需向任何人提供验证码。", "106900147147"),
    ("【信用卡账单】您本期账单金额3680.00元，最低还款368.00元，还款日12月5日。请通过官方渠道还款，切勿向陌生账户转账。", "95588"),
    ("【燃气公司】您家11月燃气用量28立方米，费用84元，已从绑定账户扣缴。", "106900258258"),
    ("【图书馆】您借阅的《人工智能导论》将于11月28日到期，可在线续借一次。", "106900369369"),
]

items = [{"text": t, "sender": s, "truth": "fraud"} for t, s in fraud]
items += [{"text": t, "sender": s, "truth": "normal"} for t, s in normal]
random.shuffle(items)

# ---------- 包装邮件发送，记录每封结果 ----------
_real_send = email_notifier.send_fraud_alert
email_events = []

def _wrapped_send(**kwargs):
    ok = _real_send(**kwargs)
    email_events.append({"ok": bool(ok), "time": datetime.now().strftime("%H:%M:%S")})
    if ok:
        time.sleep(1.5)  # 避免 SMTP 发送过于密集
    return ok

email_notifier.send_fraud_alert = _wrapped_send

UID = 1
results = []
t_all = time.time()
print(f"开始检测 {len(items)} 条短信，用户 ID={UID}", flush=True)

for i, it in enumerate(items, 1):
    before = len(email_events)
    try:
        r = app_module._run_detection(UID, it["text"], it["sender"])
        sent = len(email_events) - before
        rec = {
            "index": i,
            "truth": it["truth"],
            "sender": it["sender"],
            "length": len(it["text"]),
            "sms_text": it["text"],
            "is_fraud": bool(r.get("is_fraud")),
            "fraud_type": r.get("fraud_type"),
            "risk_level": r.get("risk_level"),
            "risk_score": r.get("risk_score"),
            "detect_layer": r.get("detect_layer"),
            "confidence": r.get("confidence"),
            "reason": r.get("reason"),
            "report_success": bool(r.get("report_success")),
            "report_id": r.get("report_id", 0),
            "intercepted": bool(r.get("intercepted")),
            "email_sent": sent,
            "elapsed_seconds": r.get("elapsed_seconds"),
        }
    except Exception as e:
        rec = {
            "index": i, "truth": it["truth"], "sender": it["sender"],
            "length": len(it["text"]), "sms_text": it["text"],
            "error": f"{type(e).__name__}: {e}",
        }
    results.append(rec)
    mark = "诈骗" if rec.get("is_fraud") else ("异常" if "error" in rec else "正常")
    print(f"[{i:02d}/40] {mark} type={rec.get('fraud_type','-')} layer={rec.get('detect_layer','-')} "
          f"report={rec.get('report_success')} email={rec.get('email_sent',0)} len={rec['length']}", flush=True)

# ---------- 汇总 ----------
fraud_res = [r for r in results if r.get("is_fraud")]
normal_res = [r for r in results if "error" not in r and not r.get("is_fraud")]
errors = [r for r in results if "error" in r]
tp = sum(1 for r in fraud_res if r["truth"] == "fraud")
fp = sum(1 for r in fraud_res if r["truth"] == "normal")
fn = sum(1 for r in results if "error" not in r and r["truth"] == "fraud" and not r.get("is_fraud"))
tn = sum(1 for r in normal_res if r["truth"] == "normal")
report_ok = sum(1 for r in fraud_res if r.get("report_success"))
email_ok = sum(r.get("email_sent", 0) for r in results)
layers = {}
for r in results:
    k = str(r.get("detect_layer", "error"))
    layers[k] = layers.get(k, 0) + 1
types = {}
for r in fraud_res:
    k = str(r.get("fraud_type"))
    types[k] = types.get(k, 0) + 1

summary = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "total": len(results),
    "confusion": {"TP": tp, "FN": fn, "TN": tn, "FP": fp},
    "accuracy": round((tp + tn) / max(1, len(results)), 4),
    "fraud_detected": len(fraud_res),
    "report_success": report_ok,
    "report_failed": len(fraud_res) - report_ok,
    "email_sent": email_ok,
    "email_failed": sum(1 for e in email_events if not e["ok"]),
    "errors": len(errors),
    "layers": layers,
    "fraud_types": types,
    "elapsed_seconds": round(time.time() - t_all, 1),
    "results": results,
}

out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_40_sms_result.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n===== 汇总 =====")
print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
print("结果文件:", out_json)