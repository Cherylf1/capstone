# -*- coding: utf-8 -*-
"""用标准库从 docx 提取段落、表格和标题层级。"""
import sys, zipfile, re
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

def para_text(p):
    parts = []
    for node in p.iter():
        if node.tag == W + "t" and node.text:
            parts.append(node.text)
        elif node.tag == W + "tab":
            parts.append("\t")
        elif node.tag in (W + "br", W + "cr"):
            parts.append("\n")
    return "".join(parts)

def para_style(p):
    ppr = p.find(W + "pPr")
    if ppr is None:
        return ""
    st = ppr.find(W + "pStyle")
    return st.get(W + "val") if st is not None else ""

def table_text(tbl):
    rows = []
    for tr in tbl.findall(W + "tr"):
        cells = []
        for tc in tr.findall(W + "tc"):
            texts = []
            for p in tc.findall(W + "p"):
                t = para_text(p)
                if t:
                    texts.append(t)
            cells.append(" / ".join(texts))
        rows.append(" | ".join(cells))
    return rows

def main(path, out):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    body = root.find(W + "body")
    lines = []
    idx = 0
    for child in body:
        if child.tag == W + "p":
            t = para_text(child).strip()
            if not t:
                continue
            st = para_style(child)
            prefix = f"[{st}] " if st else ""
            lines.append(f"{idx:04d} {prefix}{t}")
            idx += 1
        elif child.tag == W + "tbl":
            lines.append(f"--- TABLE {idx} ---")
            for row in table_text(child):
                lines.append(f"    {row}")
            lines.append("--- END TABLE ---")
            idx += 1
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("paragraphs/items:", idx, "chars:", sum(len(x) for x in lines))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])