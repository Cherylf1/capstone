# -*- coding: utf-8 -*-
"""用 sample/ 数据集随机抽样检测并写入本地数据库。

【演示数据归属】本脚本默认只灌入指定账号 Cheryl（MySQL user_id=1）。
桶 1 的 370 条历史举报主要由本脚本灌入，属于演示数据，不是检测流程自然产生。
如需灌入其它账号，请显式传入 --user-id，且目标账号须为 MySQL users.id。

用途：清空指定用户的旧举报记录后，从 label00~label04 分层随机抽样，
逐条走真实检测流程，把诈骗结果写入 report_records，把正常结果写入
normal_sms（正常样本不会出现在举报记录页）。

用法：
    python seed_sample_reports.py --user-id 1 --per-class 60 --reset
"""
import argparse
import csv
import os
import random
import sqlite3
from datetime import datetime

import database as db
from fraud_detector import detect_fraud
from fraud_type_classifier import CATEGORIES, classify_type

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample")
DB_PATH = os.path.join(BASE_DIR, "fraud_system.db")

# 文件名 -> (类别, 编码, 是否正常)
SOURCES = [
    ("label00-last.csv", "Normal", "utf-8", True),
    ("label01-last.csv", "Impersonating Police", "utf-8", False),
    ("label02-last.csv", "Loan Scam", "utf-8", False),
    ("label03-last.csv", "Impersonating Customer Service", "utf-8", False),
    ("label04-last.csv", "Impersonating Acquaintance", "gbk", False),
]


def load_contents(filename: str, encoding: str) -> list[str]:
    path = os.path.join(SAMPLE_DIR, filename)
    rows: list[str] = []
    seen = set()
    with open(path, "r", encoding=encoding, errors="ignore", newline="") as f:
        for row in csv.DictReader(f):
            text = (row.get("content") or "").strip()
            if text and text not in seen:
                seen.add(text)
                rows.append(text)
    return rows


def backup_database() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = f"{DB_PATH}.bak-{stamp}"
    src = sqlite3.connect(DB_PATH)
    dst = sqlite3.connect(target)
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    return target


def reset_user_data(uid: int) -> None:
    conn = db.get_conn()
    conn.execute("DELETE FROM report_records WHERE user_id = ?", (uid,))
    conn.execute(
        "DELETE FROM normal_sms WHERE user_id = ? AND source IN ('detected_normal', 'batch_detected_normal')",
        (uid,),
    )
    conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--per-class", type=int, default=60,
                        help="每个类别抽取的样本数；5 类合计 = 300（默认）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reset", action="store_true",
                        help="先清空该用户的举报记录和检测产生的正常样本")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    if args.reset:
        backup = backup_database()
        print(f"[backup] {backup}")
        reset_user_data(args.user_id)
        print(f"[reset] cleared reports and detected normal samples for user {args.user_id}")

    tasks = []
    for filename, category, encoding, is_normal in SOURCES:
        contents = load_contents(filename, encoding)
        take = min(args.per_class, len(contents))
        picked = rng.sample(contents, take)
        tasks.extend((text, category, is_normal) for text in picked)
        print(f"[load] {filename}: {len(contents)} unique -> sampled {take}")

    rng.shuffle(tasks)
    print(f"[detect] {len(tasks)} samples queued")

    inserted_reports = 0
    inserted_normals = 0
    fp = 0
    fn = 0
    type_counts = {c: 0 for c in CATEGORIES}

    for index, (text, source_category, is_normal) in enumerate(tasks, 1):
        result = detect_fraud(text, user_id=args.user_id)

        if is_normal:
            # 真实正常样本始终归入 normal_sms，确保举报记录页不出现正常短信
            db.add_normal_sms(
                args.user_id, text,
                source="batch_detected_normal", category=source_category,
            )
            inserted_normals += 1
            if result.is_fraud:
                fp += 1
        else:
            if result.is_fraud:
                fraud_type = result.fraud_type
                if fraud_type not in CATEGORIES:
                    refined = classify_type(text)
                    fraud_type = refined["fraud_type"] if refined else CATEGORIES[0]
                db.add_report(
                    user_id=args.user_id,
                    sms_content=text,
                    fraud_type=fraud_type,
                    risk_level=result.risk_level,
                    risk_score=result.risk_score,
                    detect_reason=result.reason,
                    detect_layer=result.detect_layer,
                )
                inserted_reports += 1
                type_counts[fraud_type] = type_counts.get(fraud_type, 0) + 1
            else:
                db.add_normal_sms(
                    args.user_id, text,
                    source="batch_detected_normal", category=source_category,
                )
                inserted_normals += 1
                fn += 1

        if index % 25 == 0 or index == len(tasks):
            print(f"[progress] {index}/{len(tasks)} | reports={inserted_reports} normals={inserted_normals}")

    print("\n===== summary =====")
    print(f"user_id            : {args.user_id}")
    print(f"reports inserted   : {inserted_reports}")
    print(f"normals inserted   : {inserted_normals}")
    print(f"normal false positive: {fp}")
    print(f"fraud false negative : {fn}")
    print("report types       :", type_counts)
    print(f"detected normal count: {db.count_detected_normal_sms(args.user_id)}")


if __name__ == "__main__":
    main()
