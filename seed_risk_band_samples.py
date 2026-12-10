# -*- coding: utf-8 -*-
"""生成 50 条 Medium、50 条 Low 风险样本并走检测流程写入举报记录。

【演示数据归属】本脚本默认只灌入指定账号 Cheryl（MySQL user_id=1）。
这些 Medium/Low 分层演示样本会叠加到桶 1，属于演示数据，不是真实检测产出。

说明：
- 这些是用于演示风险分层的中文短信样本，风险等级按样本设计归属
  （Medium: 34-66，Low: 0-33）。
- 每条样本仍会调用 detect_fraud() 真实跑一遍检测，记录检测层级、原因和置信度，
  诈骗类型优先采用检测结果；检测为 Normal 时回退到样本预设的四分类类型。
- 只追加到指定用户，不清理已有数据。

用法：
    python seed_risk_band_samples.py --user-id 1
"""
import argparse
import itertools
import random

import database as db
from fraud_detector import detect_fraud
from fraud_type_classifier import CATEGORIES, classify_type

BANKS = ["招商银行", "工商银行", "建设银行", "农业银行", "中国银行",
         "邮政储蓄银行", "交通银行", "平安银行", "中信银行", "浦发银行"]
PLATFORMS = ["京东", "淘宝", "拼多多", "美团", "携程", "抖音", "支付宝", "微信"]
OFFICES = ["朝阳分局", "海淀分局", "天河分局", "浦东分局", "南山分局",
           "西湖分局", "鼓楼分局", "锦江分局", "历下分局", "雁塔分局"]
AMOUNTS = ["380", "580", "880", "1,200", "2,000", "3,800", "5,000", "8,800"]
NAMES = ["张伟", "李娜", "王强", "刘洋", "陈静", "赵磊", "周敏", "孙浩"]
PHONES = ["010-8888-1024", "021-6688-2048", "020-8899-3072", "0755-6688-4096",
          "0571-8899-5120", "028-6688-6144", "025-8899-7168", "029-6688-8192"]
COMPANIES = ["恒信商贸", "中盛人力", "博远集团", "华泰实业", "启明科技"]
EXPRESS = ["顺丰", "中通", "圆通", "韵达", "京东物流"]
SERVICES = ["家政保洁", "空调维修", "体检", "洗车", "摄影"]
STATIONS = ["菜鸟驿站", "丰巢柜", "社区驿站", "公司前台"]

MEDIUM_BASES = [
    ("Impersonating Police",
     "您好，我是{office}公安局的民警，系统显示您名下有一张银行卡涉嫌洗钱，"
     "请尽快联系{phone}配合调查，否则将采取强制措施。"),
    ("Impersonating Police",
     "您好，这里是大连市公安局，有一份协查通知需要您本人签收，"
     "请回拨{phone}核实，逾期视为放弃申辩。"),
    ("Impersonating Customer Service",
     "您好，我是{bank}客服，系统显示您的账户存在异常登录，"
     "请点击链接核实身份，否则账户将被冻结。"),
    ("Loan Scam",
     "您好，{bank}推出无抵押信用贷款，最高额度{amount}万，"
     "点击链接即可申请，当天放款，无需担保。"),
    ("Loan Scam",
     "尊敬的客户，您有一笔{amount}元的贷款额度待激活，"
     "请提供身份证和银行卡信息完成提现，额度仅保留今天。"),
    ("Impersonating Acquaintance",
     "{name}，我是你领导，现在有个急事需要你帮忙转账{amount}元，"
     "稍后还你，先不要声张。"),
    ("Impersonating Acquaintance",
     "您好，我是您孩子的班主任，学校要收取{amount}元资料费，"
     "请转到指定账户，谢谢配合。"),
    ("Impersonating Customer Service",
     "尊敬的客户，您在{platform}的订单出现异常，需联系客服办理退款，"
     "请提供银行卡号和短信验证码。"),
    ("Impersonating Customer Service",
     "您好，我是{company}财务，您有一笔{amount}元劳动补贴待领取，"
     "请提供收款账户，逾期不再补发。"),
    ("Impersonating Customer Service",
     "您好，这里是{express}客服，您的快递在运输中丢失，我们将为您理赔，"
     "请添加客服微信办理。"),
]

LOW_BASES = [
    ("Impersonating Customer Service",
     "您好，您有一份快递未签收，请点击链接确认收货地址，逾期将退回。"),
    ("Impersonating Customer Service",
     "尊敬的客户，您的账户积分即将过期，请点击链接兑换礼品，逾期作废。"),
    ("Impersonating Customer Service",
     "您好，您的话费余额不足，请点击链接充值，否则将影响正常使用。"),
    ("Impersonating Customer Service",
     "您好，您有一笔退款待处理，请添加客服微信办理，逾期视为放弃。"),
    ("Impersonating Customer Service",
     "尊敬的客户，您的信用卡账单已出，请点击链接查看并按时还款。"),
    ("Impersonating Customer Service",
     "您好，{platform}新用户专享福利，点击链接领取{amount}元优惠券，仅限今天。"),
    ("Impersonating Customer Service",
     "您好，您预约的{service}服务已确认，如需改期请点击链接操作。"),
    ("Impersonating Customer Service",
     "尊敬的客户，您的保单即将到期，请点击链接续保，避免保障中断。"),
    ("Impersonating Customer Service",
     "您好，您有一份{amount}元话费红包待领取，登录链接即可查看。"),
    ("Impersonating Customer Service",
     "您好，{company}诚邀您参加产品体验活动，点击链接填写信息即可报名。"),
]

MEDIUM_SCORES = [42, 46, 50, 54, 58, 62, 64]
LOW_SCORES = [12, 16, 20, 24, 28, 32]


def build_samples(bases, count, seed):
    """每个模板生成 count/10 个变体，共 count 条唯一短信。"""
    rng = random.Random(seed)
    per_base = count // len(bases)
    samples = []
    seen = set()
    for index, (intended_type, template) in enumerate(bases):
        for variant in range(per_base):
            values = {
                "bank": BANKS[(index + variant) % len(BANKS)],
                "platform": PLATFORMS[(index + variant) % len(PLATFORMS)],
                "office": OFFICES[(index + variant) % len(OFFICES)],
                "amount": AMOUNTS[(index * 2 + variant) % len(AMOUNTS)],
                "name": NAMES[(index + variant) % len(NAMES)],
                "phone": PHONES[(index + variant) % len(PHONES)],
                "company": COMPANIES[(index + variant) % len(COMPANIES)],
                "express": EXPRESS[(index + variant) % len(EXPRESS)],
                "service": SERVICES[(index + variant) % len(SERVICES)],
            }
            text = template.format(**values)
            if text in seen:
                text = text + "（编号{:03d}）".format(index * per_base + variant + 1)
            seen.add(text)
            samples.append((text, intended_type))
    rng.shuffle(samples)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--medium", type=int, default=50)
    parser.add_argument("--low", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    medium = build_samples(MEDIUM_BASES, args.medium, args.seed)
    low = build_samples(LOW_BASES, args.low, args.seed + 1)
    tasks = [(text, t, "中", MEDIUM_SCORES[i % len(MEDIUM_SCORES)])
             for i, (text, t) in enumerate(medium)]
    tasks += [(text, t, "低", LOW_SCORES[i % len(LOW_SCORES)])
              for i, (text, t) in enumerate(low)]

    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    counts = {"中": 0, "低": 0}
    type_counts = {}
    for index, (text, intended_type, risk_level, risk_score) in enumerate(tasks, 1):
        result = detect_fraud(text, user_id=args.user_id)

        fraud_type = result.fraud_type if result.fraud_type in CATEGORIES else None
        if fraud_type is None:
            refined = classify_type(text)
            fraud_type = refined["fraud_type"] if refined else intended_type
        if fraud_type not in CATEGORIES:
            fraud_type = intended_type

        reason = "[risk-band demo] " + (result.reason or "designed risk band sample")
        db.add_report(
            user_id=args.user_id,
            sms_content=text,
            fraud_type=fraud_type,
            risk_level=risk_level,
            risk_score=risk_score,
            detect_reason=reason,
            detect_layer=result.detect_layer,
        )
        counts[risk_level] += 1
        type_counts[fraud_type] = type_counts.get(fraud_type, 0) + 1

        if index % 20 == 0 or index == len(tasks):
            print(f"[progress] {index}/{len(tasks)} | medium={counts['中']} low={counts['低']}")

    print("\n===== summary =====")
    print("user_id      :", args.user_id)
    print("medium added :", counts["中"])
    print("low added    :", counts["低"])
    print("types        :", type_counts)
    print("total reports:", db.count_reports(args.user_id))


if __name__ == "__main__":
    main()
