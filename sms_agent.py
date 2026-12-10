# sms_agent.py
# LangGraph 智能体：单条检测 + 批量检测 + 操作日志（多租户隔离）
from typing import TypedDict
from langgraph.graph import StateGraph, END
from fraud_detector import detect_fraud, FraudResult
import requests
import json
import os
from datetime import datetime
import database as db

REPORT_SERVER = "http://127.0.0.1:8000"


# ========== 操作日志工具（按 user_id 隔离） ==========

def log_operation(user_id: int, action: str, detail: str, result: str = "success"):
    """记录一条系统操作日志到 SQLite（按用户隔离）"""
    db.add_log(user_id, action, detail, result)


# ========== 1. 定义状态 ==========
class SMSState(TypedDict):
    sms_text: str
    user_id: int
    sender: str
    detect_result: FraudResult | None
    intercepted: bool
    report_success: bool
    report_id: int
    logs: list


# ========== 2. 定义节点 ==========

def detect_node(state: SMSState) -> SMSState:
    """节点1：三层检测（规则引擎 → ML分类 → LLM兜底）"""
    print("🔍 [Agent] Running three-layer detection...")
    result = detect_fraud(state["sms_text"], user_id=state.get("user_id", 0), sender=state.get("sender", None))
    state["detect_result"] = result
    _LAYER_TAGS = {
        "sender_whitelist": "发送方白名单/Sender Whitelist",
        "rule_engine": "规则引擎/Rule Engine",
        "rule_engine (offline)": "规则引擎(离线)/Rule Engine (Offline)",
        "ml_classifier": "ML分类层/ML Classifier",
        "ml+llm_fusion": "ML+LLM融合/Fusion",
        "llm": "LLM语义层/LLM Layer",
    }
    layer_tag = _LAYER_TAGS.get(result.detect_layer, result.detect_layer)
    state["logs"].append(
        f"[{datetime.now().strftime('%H:%M:%S')}] {layer_tag}判定 → {'诈骗/Fraud' if result.is_fraud else '正常/Normal'}"
    )
    return state


def intercept_node(state: SMSState) -> SMSState:
    """节点2：执行拦截"""
    print("🚫 [Agent] Fraud detected, intercepting")
    state["intercepted"] = True
    state["logs"].append(
        f"[{datetime.now().strftime('%H:%M:%S')}] 已拦截/Intercepted, 类型/Type：{state['detect_result'].fraud_type}"
    )
    return state


def report_node(state: SMSState) -> SMSState:
    """节点3：自动举报到模拟平台（带 X-User-ID）"""
    print("📤 [Agent] Submitting report...")
    uid = state.get("user_id", 0)
    r = state["detect_result"]
    detail_json = json.dumps({
        "matched_rules": r.matched_rules,
        "rag_cases": r.rag_cases,
        "ml_probability": r.ml_probability,
        "ml_backend": r.ml_backend,
        "sender_profile": r.sender_profile,
        "dimension_breakdown": r.dimension_breakdown,
        "confidence": r.confidence,
        "source": "single_detect",
    }, ensure_ascii=False)
    try:
        resp = requests.post(
            f"{REPORT_SERVER}/api/report",
            json={
                "sms_content": state["sms_text"],
                "fraud_type": r.fraud_type,
                "risk_level": r.risk_level,
                "risk_score": r.risk_score,
                "detect_reason": r.reason,
                "detect_layer": r.detect_layer,
                "detail_json": detail_json,
            },
            headers={"X-User-ID": str(uid)},
            timeout=10
        )
        data = resp.json()
        state["report_success"] = data.get("code") == 200
        state["report_id"] = data.get("report_id", 0)
        state["logs"].append(
            f"[{datetime.now().strftime('%H:%M:%S')}] 举报成功/Report submitted ID:{state['report_id']}"
        )
    except Exception as e:
        state["report_success"] = False
        state["logs"].append(f"[{datetime.now().strftime('%H:%M:%S')}] 举报失败/Report failed：{e}")
    return state


def pass_node(state: SMSState) -> SMSState:
    """节点4：正常放行"""
    print("✅ [Agent] Not fraud, passing through")
    state["intercepted"] = False
    state["logs"].append(f"[{datetime.now().strftime('%H:%M:%S')}] 正常放行/Passed")
    return state


# ========== 3. 条件路由 ==========

def route_after_detect(state: SMSState) -> str:
    return "intercept" if state["detect_result"].is_fraud else "pass"


# ========== 4. 构建 LangGraph 图 ==========

def build_sms_agent():
    workflow = StateGraph(SMSState)
    workflow.add_node("detect", detect_node)
    workflow.add_node("intercept", intercept_node)
    workflow.add_node("report", report_node)
    workflow.add_node("pass", pass_node)

    workflow.set_entry_point("detect")
    workflow.add_conditional_edges(
        "detect",
        route_after_detect,
        {"intercept": "intercept", "pass": "pass"}
    )
    workflow.add_edge("intercept", "report")
    workflow.add_edge("report", END)
    workflow.add_edge("pass", END)

    return workflow.compile()


# ========== 5. 单条处理（按 user_id 隔离） ==========

def process_sms(sms_text: str, user_id: int = 0, sender: str = None) -> dict:
    agent = build_sms_agent()
    initial_state = SMSState(
        sms_text=sms_text,
        user_id=user_id,
        sender=sender or "",
        detect_result=None,
        intercepted=False,
        report_success=False,
        report_id=0,
        logs=[]
    )
    t0 = datetime.now()
    final_state = agent.invoke(initial_state)
    elapsed = (datetime.now() - t0).total_seconds()
    r = final_state["detect_result"]

    # 只记录诈骗检测到操作日志（正常检测不记录，避免正常样本出现在举报平台）
    if r.is_fraud:
        log_operation(
            user_id=user_id,
            action="single_detect",
            detail=f"fraud={r.is_fraud}, type={r.fraud_type}, layer={r.detect_layer}",
            result="success"
        )

    return {
        "sms_text": final_state["sms_text"],
        "is_fraud": r.is_fraud,
        "fraud_type": r.fraud_type,
        "risk_level": r.risk_level,
        "risk_score": r.risk_score,
        "dimension_breakdown": r.dimension_breakdown,
        "confidence": r.confidence,
        "reason": r.reason,
        "detect_layer": r.detect_layer,
        "sender_profile": r.sender_profile,
        "matched_rules": r.matched_rules,
        "rag_cases": r.rag_cases,
        "ml_probability": r.ml_probability,
        "ml_backend": r.ml_backend,
        "elapsed_seconds": round(elapsed, 3),
        "intercepted": final_state["intercepted"],
        "report_success": final_state["report_success"],
        "report_id": final_state["report_id"],
        "logs": final_state["logs"]
    }


# ========== 6. 批量检测（按 user_id 隔离） ==========

def process_batch(sms_list: list[str], auto_report: bool = True, user_id: int = 0) -> dict:
    results = []
    fraud_count = 0
    normal_count = 0
    report_success_count = 0
    total_time_start = datetime.now()

    for idx, text in enumerate(sms_list):
        text = text.strip()
        if not text:
            continue

        t0 = datetime.now()
        try:
            det_result = detect_fraud(text, user_id=user_id)
            elapsed = (datetime.now() - t0).total_seconds()

            item = {
                "index": idx + 1,
                "sms_text": text,
                "is_fraud": det_result.is_fraud,
                "fraud_type": det_result.fraud_type,
                "risk_level": det_result.risk_level,
                "risk_score": det_result.risk_score,
                "dimension_breakdown": det_result.dimension_breakdown,
                "reason": det_result.reason,
                "detect_layer": det_result.detect_layer,
                "confidence": det_result.confidence,
                "sender_profile": det_result.sender_profile,
                "matched_rules": det_result.matched_rules,
                "ml_probability": det_result.ml_probability,
                "ml_backend": det_result.ml_backend,
                "elapsed_seconds": round(elapsed, 3),
                "reported": False,
                "report_id": 0,
            }

            if det_result.is_fraud:
                fraud_count += 1
                if auto_report:
                    try:
                        detail_json = json.dumps({
                            "matched_rules": det_result.matched_rules,
                            "rag_cases": det_result.rag_cases,
                            "ml_probability": det_result.ml_probability,
                            "ml_backend": det_result.ml_backend,
                            "sender_profile": det_result.sender_profile,
                            "dimension_breakdown": det_result.dimension_breakdown,
                            "confidence": det_result.confidence,
                            "source": "batch_detect",
                        }, ensure_ascii=False)
                        resp = requests.post(
                            f"{REPORT_SERVER}/api/report",
                            json={
                                "sms_content": text,
                                "fraud_type": det_result.fraud_type,
                                "risk_level": det_result.risk_level,
                                "risk_score": det_result.risk_score,
                                "detect_reason": det_result.reason,
                                "detect_layer": det_result.detect_layer,
                                "detail_json": detail_json,
                            },
                            headers={"X-User-ID": str(user_id)},
                            timeout=10
                        )
                        data = resp.json()
                        if data.get("code") == 200:
                            item["reported"] = True
                            item["report_id"] = data.get("report_id", 0)
                            report_success_count += 1
                    except Exception as e:
                        item["report_error"] = str(e)
            else:
                normal_count += 1

            results.append(item)

        except Exception as e:
            results.append({
                "index": idx + 1,
                "sms_text": text,
                "is_fraud": False,
                "fraud_type": "Error",
                "risk_level": "低",
                "reason": str(e),
                "detect_layer": "error",
                "elapsed_seconds": 0,
                "reported": False,
                "report_id": 0,
            })

    total_elapsed = (datetime.now() - total_time_start).total_seconds()
    avg_time = total_elapsed / len(results) if results else 0

    summary = {
        "total": len(results),
        "fraud_count": fraud_count,
        "normal_count": normal_count,
        "reported_count": report_success_count,
        "total_elapsed": round(total_elapsed, 2),
        "avg_response_time": round(avg_time, 3),
    }

    # 只在检测到诈骗时记录批量检测日志
    if fraud_count > 0:
        log_operation(
            user_id=user_id,
            action="batch_detect",
            detail=f"total={len(results)}, fraud={fraud_count}, reported={report_success_count}",
            result="success"
        )

    return {"summary": summary, "results": results}


if __name__ == "__main__":
    print("=" * 50)
    print("Testing single detection: fraud SMS")
    print("=" * 50)
    r1 = process_sms("【公安局】您涉嫌洗钱案件，请将资金转入安全账户 6222****8888，否则立即逮捕！", user_id=1)
    print(json.dumps(r1, ensure_ascii=False, indent=2))
