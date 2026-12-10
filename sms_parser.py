# sms_parser.py
# 手机短信备份文件解析器
# 支持：Android XML (SMS Backup & Restore)、iOS 导出格式、CSV、TXT
# 自动提取短信内容和发送号码

import xml.etree.ElementTree as ET
import re
import csv
import io


def parse_android_xml(content: str) -> list[dict]:
    """
    解析 Android SMS Backup & Restore 格式的 XML 文件。
    格式: <smses><sms address="号码" body="内容" date="时间" type="1/2"/></smses>
    type=1 为接收，type=2 为发送
    """
    results = []
    try:
        root = ET.fromstring(content)
        for sms in root.iter("sms"):
            address = sms.get("address", "")
            body = sms.get("body", "")
            date = sms.get("date", "")
            msg_type = sms.get("type", "1")
            if body:
                results.append({
                    "phone": _normalize_phone(address),
                    "content": body.strip(),
                    "date": date,
                    "type": "received" if msg_type == "1" else "sent",
                    "source": "android_xml",
                })
        # 也支持 mms 标签
        for mms in root.iter("mms"):
            parts = []
            for part in mms.iter("part"):
                if part.get("ct") == "text/plain":
                    parts.append(part.get("text", ""))
            body = " ".join(parts)
            address = mms.get("address", "")
            if body:
                results.append({
                    "phone": _normalize_phone(address),
                    "content": body.strip(),
                    "date": mms.get("date", ""),
                    "type": "mms",
                    "source": "android_xml",
                })
    except ET.ParseError:
        pass
    return results


# 行首时间前缀，如 "[2024-01-01 12:00]"、"【2024/01/01】"
_TIME_PREFIX_RE = re.compile(
    r'^\s*[\[\(【]?\d{2,4}[-/年]\d{1,2}[-/月]\d{1,2}日?'
    r'(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?[\]\)】]?\s*'
)
# 号码行：行首号码 + 冒号 + 内容，或整行只有号码
_PHONE_WITH_COLON_RE = re.compile(r'^(?P<phone>\+?\d[\d\-]{1,19})\s*[:：]\s*(?P<rest>.*)$')
_PHONE_ONLY_RE = re.compile(r'^(?P<phone>\+?\d[\d\-]{5,19})$')

# SmsForwarder 等转发工具会在正文末尾追加转发元数据，例如：
#   SIM1_测试运营商_18888888888
#   SubId：0
#   2026-09-20 22:20:24
# 这些不属于短信正文，入库前统一剥离。
_FORWARD_FOOTER_RE = re.compile(
    r'(?:\r?\n)+\s*'
    r'(?:SIM\d+_[^\r\n]*\r?\n\s*)?'
    r'SubId\s*[:：]\s*[^\r\n]*'
    r'(?:\r?\n\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?|\[receiveTime\]))?'
    r'\s*$',
    re.IGNORECASE,
)


def strip_forward_footer(text: str) -> str:
    """去掉转发工具追加在正文末尾的 SIM/SubId/时间 元数据块。

    只匹配位于文本末尾的完整块；剥离后为空时保留原文，避免误删整条短信。
    """
    if not text:
        return text
    cleaned = _FORWARD_FOOTER_RE.sub("", text).strip()
    return cleaned or text.strip()


def _match_phone_header(line: str):
    """判断一行是否为"号码[: 内容]"格式的对话头，是则返回 (号码, 内容)。"""
    for stripped in (line.strip(), _TIME_PREFIX_RE.sub("", line, count=1).strip()):
        m = _PHONE_WITH_COLON_RE.match(stripped)
        if m:
            # 有冒号时允许 10086 这类短号
            if sum(ch.isdigit() for ch in m.group("phone")) >= 3:
                return m.group("phone"), (m.group("rest") or "").strip()
            continue
        m = _PHONE_ONLY_RE.match(stripped)
        if m:
            # 整行只有号码时要求至少 7 位，避免把日期、取件码片段当号码
            if sum(ch.isdigit() for ch in m.group("phone")) >= 7:
                return m.group("phone"), ""
    return None


def _looks_like_ios_txt(content: str) -> bool:
    """只有明显的对话导出格式才走 iOS 解析，否则按纯文本逐行处理。"""
    non_empty = [ln.strip() for ln in content.split("\n") if ln.strip()]
    if not non_empty:
        return False
    headers = [ln for ln in non_empty if _match_phone_header(ln)]
    if len(headers) >= 2:
        return True
    return len(headers) == 1 and _match_phone_header(non_empty[0]) is not None


def parse_ios_export(content: str, filename: str = "") -> list[dict]:
    """
    解析 iOS 短信导出格式。
    支持 iMazing XML、iExplorer TXT、通用对话导出格式。
    """
    results = []

    # 尝试 iMazing XML 格式
    if filename.endswith(".xml") or content.strip().startswith("<?xml"):
        try:
            root = ET.fromstring(content)
            # iMazing 格式: <message><handle>号码</handle><text>内容</text></message>
            for msg in root.iter():
                if msg.tag in ("message", "Message", "sms"):
                    handle = msg.find("handle") or msg.find("Handle") or msg.find("address")
                    text = msg.find("text") or msg.find("Text") or msg.find("body")
                    if text is not None and text.text:
                        phone = handle.text if handle is not None else ""
                        results.append({
                            "phone": _normalize_phone(phone),
                            "content": text.text.strip(),
                            "date": "",
                            "type": "received",
                            "source": "ios_xml",
                        })
            if results:
                return results
        except ET.ParseError:
            pass

    # 通用 TXT 对话格式
    # 常见格式: "号码: 消息" 或 "[时间] 号码: 消息"
    lines = content.split("\n")
    current_phone = ""
    buffer = []

    for line in lines:
        line = line.strip()
        if not line:
            if buffer:
                results.append({
                    "phone": current_phone,
                    "content": " ".join(buffer).strip(),
                    "date": "",
                    "type": "received",
                    "source": "ios_txt",
                })
                buffer = []
            continue

        # 检测是否是新对话的开头：行首为号码（可选带时间前缀），
        # 号码后跟冒号或直接结束。正文里的号码片段（如 8-2-301）不会被误判。
        header = _match_phone_header(line)
        if header:
            if buffer:
                results.append({
                    "phone": current_phone,
                    "content": " ".join(buffer).strip(),
                    "date": "",
                    "type": "received",
                    "source": "ios_txt",
                })
                buffer = []
            current_phone = _normalize_phone(header[0])
            if header[1]:
                buffer.append(header[1])
        else:
            buffer.append(line)

    if buffer:
        results.append({
            "phone": current_phone,
            "content": " ".join(buffer).strip(),
            "date": "",
            "type": "received",
            "source": "ios_txt",
        })

    return [r for r in results if r["content"]]


def parse_csv(content: str) -> list[dict]:
    """解析 CSV 格式（第一列为内容，可选第二列为号码）"""
    results = []
    reader = csv.reader(io.StringIO(content))
    for row in reader:
        if not row:
            continue
        content_text = row[0].strip() if row else ""
        phone = row[1].strip() if len(row) > 1 else ""
        # 跳过表头行
        if content_text.lower() in ("content", "sms_content", "text", "message", "短信内容"):
            continue
        if content_text:
            results.append({
                "phone": _normalize_phone(phone),
                "content": content_text,
                "date": "",
                "type": "unknown",
                "source": "csv",
            })
    return results


def parse_txt(content: str) -> list[dict]:
    """解析纯 TXT（每行一条短信）"""
    results = []
    for line in content.split("\n"):
        line = line.strip()
        if line:
            results.append({
                "phone": "",
                "content": line,
                "date": "",
                "type": "unknown",
                "source": "txt",
            })
    return results


def _normalize_phone(phone: str) -> str:
    """标准化电话号码格式"""
    if not phone:
        return ""
    # 去除非数字和+号
    cleaned = re.sub(r'[^\d+]', '', phone)
    # 中国手机号格式化
    if cleaned.startswith('+86') and len(cleaned) == 13:
        return cleaned[3:]
    if cleaned.startswith('86') and len(cleaned) == 13:
        return cleaned[2:]
    return cleaned


def parse_sms_file(content: str, filename: str) -> list[dict]:
    """
    统一入口：根据文件名自动选择解析器。
    返回 [{phone, content, date, type, source}]
    """
    ext = filename.lower().split(".")[-1] if "." in filename else ""

    if ext == "xml":
        # 先尝试 Android，再尝试 iOS
        results = parse_android_xml(content)
        if not results:
            results = parse_ios_export(content, filename)
        return results

    if ext == "csv":
        return parse_csv(content)

    if ext == "txt":
        # TXT 可能是 iOS 对话导出或纯文本。只有确认是对话格式才走 iOS 解析，
        # 避免正文里的数字片段被误当成号码并删除。
        if _looks_like_ios_txt(content):
            return parse_ios_export(content, filename)
        return parse_txt(content)

    # 默认按纯文本处理
    return parse_txt(content)


if __name__ == "__main__":
    # 测试 Android XML
    android_sample = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
    <smses count="2">
      <sms address="+8613800138000" body="【公安局】您涉嫌洗钱，请转账到安全账户" date="1700000000" type="1" />
      <sms address="10086" body="您的话费余额不足，请及时充值" date="1700000001" type="1" />
    </smses>"""

    print("=== Android XML ===")
    for r in parse_android_xml(android_sample):
        print(f"  {r['phone']}: {r['content'][:50]}")

    print()
    print("=== TXT ===")
    txt_sample = "13800138000: 您的快递已到驿站\n10086: 话费余额不足"
    for r in parse_txt(txt_sample):
        print(f"  {r['phone']}: {r['content'][:50]}")
