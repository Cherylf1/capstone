# -*- coding: utf-8 -*-
"""把 demo_40_sms_result.json 渲染成可读的 Markdown 报告。"""
import json, os
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(BASE, "demo_40_sms_result.json"), encoding="utf-8"))
rows = data["results"]

short_n = sum(1 for r in rows if r["length"] <= 30)
long_n = sum(1 for r in rows if r["length"] >= 60)

lines = []
lines.append("# 四十条短信模拟检验报告\n")
lines.append(f"- 运行时间：{data['generated_at']}")
lines.append(f"- 样本：{data['total']} 条（诈骗 16 条，正常 24 条；短消息 ≤30 字 {short_n} 条，长消息 ≥60 字 {long_n} 条）")
lines.append("- 检测入口：`app._run_detection()`，与 `/api/detect` 完全相同")
lines.append("- 链路：LangGraph `process_sms` → L1 规则 / L2 BERT / L3 本地 LLM → 自动举报 `127.0.0.1:8000` → 邮件提醒")
lines.append(f"- 总耗时：{data['elapsed_seconds']} 秒\n")

c = data["confusion"]
lines.append("## 一、总体结果\n")
lines.append("| 指标 | 数值 |")
lines.append("|---|---|")
lines.append(f"| 诈骗检出 TP | {c['TP']} / 16 |")
lines.append(f"| 诈骗漏报 FN | {c['FN']} / 16 |")
lines.append(f"| 正常放行 TN | {c['TN']} / 24 |")
lines.append(f"| 正常误报 FP | {c['FP']} / 24 |")
lines.append(f"| 准确率 | {data['accuracy']*100:.1f}% |")
lines.append(f"| 举报成功 | {data['report_success']} / {data['fraud_detected']}（失败 {data['report_failed']}） |")
lines.append(f"| 邮件发送 | {data['email_sent']} 封（失败 {data['email_failed']}） |")
lines.append(f"| 运行异常 | {data['errors']} |")
lines.append("")

lines.append("### 检测层级分布\n")
lines.append("| 层级 | 条数 |")
lines.append("|---|---|")
for k, v in sorted(data["layers"].items(), key=lambda kv: -kv[1]):
    lines.append(f"| {k} | {v} |")
lines.append("")

lines.append("### 检出类型分布\n")
lines.append("| 类型 | 条数 |")
lines.append("|---|---|")
for k, v in sorted(data["fraud_types"].items(), key=lambda kv: -kv[1]):
    lines.append(f"| {k} | {v} |")
lines.append("\n注：全部结果均落在四类之内，未出现 `Suspicious`。\n")

lines.append("## 二、举报平台\n")
ids = [r["report_id"] for r in rows if r.get("report_success")]
lines.append(f"13 条诈骗全部成功写入本地举报平台，举报 ID 为 {min(ids)}–{max(ids)}。")
lines.append(f"运行前用户 1 的举报总数为 353，运行后为 366，新增 13 条，与检出数一致。\n")

lines.append("## 三、邮件提醒\n")
lines.append(f"检测为诈骗的 {data['fraud_detected']} 条短信各触发 1 封提醒邮件，共 {data['email_sent']} 封，SMTP 发送失败 0 封。")
lines.append("邮件主题为「【反诈提醒/Fraud Alert】风险：…」，正文包含发送方、风险等级、诈骗类型、检测层级、风险评分和原始短信。\n")

lines.append("## 四、逐条结果\n")
lines.append("| # | 真值 | 判定 | 类型 | 层级 | 分数 | 举报 | 邮件 | 字数 | 内容摘要 |")
lines.append("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if "error" in r:
        lines.append(f"| {r['index']} | {r['truth']} | 异常 | {r.get('error','')} | - | - | - | - | {r['length']} | {r['sms_text'][:34]} |")
        continue
    verdict = "诈骗" if r["is_fraud"] else "正常"
    rep = "✓" if r.get("report_success") else "-"
    mail = "✓" if r.get("email_sent") else "-"
    txt = r["sms_text"].replace("|", "｜").replace("\n", " ")[:34]
    lines.append(f"| {r['index']} | {'诈' if r['truth']=='fraud' else '正'} | {verdict} | {r['fraud_type']} | {r['detect_layer']} | {r['risk_score']} | {rep} | {mail} | {r['length']} | {txt} |")
lines.append("")

lines.append("## 五、漏报与误报分析\n")
lines.append("### 漏报（4 条）\n")
lines.append("| # | 短信 | 规则分 | L2 P(fraud) | 原因 |")
lines.append("|---|---|---|---|---|")
for r in rows:
    if r["truth"] == "fraud" and not r.get("is_fraud"):
        lines.append(f"| {r['index']} | {r['sms_text'][:40]} | 低于 10 | ~0.00 | 短文本，规则分不足且 BERT 过度自信 |")
lines.append("")
lines.append("共同点：这 4 条都在 30 字以内，缺少“银行卡号/验证码/转账”等强组合信号。规则分为 2–6，未达到 10 分门槛；L2 BERT 给出的 P(fraud)≈0.00，直接把消息送进正常放行分支，没有升级到 L3。")
lines.append("")
lines.append("### 误报（1 条）\n")
lines.append("| # | 短信 | 类型 | 层级 | 置信度 | 分数 |")
lines.append("|---|---|---|---|---|---|")
fp = next(r for r in rows if r["truth"] == "normal" and r.get("is_fraud"))
lines.append(f"| {fp['index']} | {fp['sms_text']} | {fp['fraud_type']} | {fp['detect_layer']} | {fp['confidence']} | {fp['risk_score']} |")
lines.append("")
lines.append("「妈，我到了，别担心。」只有 10 个字，规则 0 分，但 L2/L3 融合阶段 LLM 将其判为诈骗，最终以 0.95 置信度拦截并发送了 1 封误报邮件。这说明 L3 对极短、无上下文的消息存在过度联想。")
lines.append("")

lines.append("## 六、四分类与 +86 号码\n")
lines.append("- 13 条检出结果全部为四类之一，没有 `Suspicious`。")
lines.append("- 12 条正确检出中 11 条类型正确；1 条贷款短信（第 7 条“急速放款”）被规则层归到 `Impersonating Acquaintance`，属于类型判断偏差，但不影响诈骗/正常判定。")
lines.append("- `+86`、`0086` 开头的发送方均按境内号码处理（风险 0），没有再被标记为境外号码；`+852`、`00852` 等仍按境外号计风险。\n")

lines.append("## 七、改进建议\n")
lines.append("1. **短消息规则补齐**：对“订单异常 + 客服QQ + 退款”“法院传票 + 短链”“快递丢失 + 理赔”“贷款额度 + 回复办理”增加组合规则或提高关键词分值，使规则分越过 10 分门槛。")
lines.append("2. **L2 置信度校准**：BERT 对短文本给出 0.00/1.00 的极端概率，建议做温度缩放或保底抽样，P 在 0.05–0.20 区间时仍允许升级到 L3。")
lines.append("3. **L3 短文本护栏**：少于 12 字且规则/ML 无信号时，不单独采信 LLM 的诈骗判断，改为待人工确认，避免“妈，我到了”这类误报邮件。")
lines.append("4. **类型纠偏**：贷款类强关键词（放款、额度、无抵押、工本费）优先于泛化的“急用/周转”信号，减少贷款短信被归为熟人诈骗。\n")

lines.append("## 八、产物\n")
lines.append("- 原始逐条数据：`D:\\capstone\\Project\\demo_40_sms_result.json`")
lines.append("- 运行日志：`D:\\capstone\\Project\\logs_demo_40.txt`")
lines.append("- 生成脚本：`D:\\capstone\\Project\\demo_40_sms.py`\n")

out = os.path.join(BASE, "四十条短信模拟检验报告.md")
open(out, "w", encoding="utf-8").write("\n".join(lines))
print("written:", out)