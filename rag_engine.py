# rag_engine.py
# RAG 检索增强引擎：本地向量化 + 历史诈骗案例语义检索
# 对标双通道RAG系统的全本地化设计，所有embedding和检索均在本地完成
# 使用 Ollama 本地 embedding API，不可用时回退到 TF-IDF 字符级相似度

import json
import os
import math
import urllib.request
import database as db

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"  # 轻量 embedding 模型，约274MB
FALLBACK_EMBED_MODEL = "qwen2.5:7b"  # 如果没有 nomic，用主模型做 embedding

# 内存缓存：record_id -> embedding vector
_embedding_cache = {}
_index_built = {}  # user_id -> bool
_index_records = {}  # user_id -> [(id, text, fraud_type, vector)]

# 磁盘缓存：持久化 embedding，避免重启后重新计算
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_embeddings_cache.json")


def _load_disk_cache():
    """从磁盘加载 embedding 缓存"""
    global _embedding_cache
    try:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            _embedding_cache = {int(k): v for k, v in data.items()}
    except Exception:
        _embedding_cache = {}


def _save_disk_cache():
    """保存 embedding 缓存到磁盘"""
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in _embedding_cache.items()}, f)
    except Exception:
        pass


_load_disk_cache()


def _ollama_embed(text: str, model: str = EMBED_MODEL) -> list[float] | None:
    """调用本地 Ollama embedding 接口，失败返回 None"""
    try:
        payload = json.dumps({"model": model, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("embedding")
    except Exception:
        return None


def get_embedding(text: str) -> list[float]:
    """
    获取文本的 embedding 向量。
    优先用 nomic-embed-text，回退 qwen2.5:7b，再回退 TF-IDF。
    """
    # 尝试 nomic-embed-text
    vec = _ollama_embed(text, EMBED_MODEL)
    if vec is not None:
        return vec
    # 回退到主模型
    vec = _ollama_embed(text, FALLBACK_EMBED_MODEL)
    if vec is not None:
        return vec
    # 最终回退：字符 3-gram TF-IDF 风格向量（固定维度 512）
    return _tfidf_fallback(text)


def _tfidf_fallback(text: str, dim: int = 512) -> list[float]:
    """字符 3-gram 哈希向量，作为 embedding 不可用时的降级方案"""
    vec = [0.0] * dim
    text = text.lower()
    for i in range(len(text) - 2):
        gram = text[i:i+3]
        h = hash(gram) % dim
        vec[h] += 1.0
    # L2 归一化
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """余弦相似度"""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def build_index(user_id: int = 0, force: bool = False):
    """
    从数据库构建历史诈骗案例的向量索引（按 user_id 隔离）。
    force=True 时强制重建（新增举报记录后调用）。
    有磁盘缓存，未变化的记录不重复计算 embedding。
    """
    global _index_built, _index_records
    if _index_built.get(user_id, False) and not force:
        return

    records = db.get_all_report_contents(user_id)
    user_records = []
    cache_dirty = False
    for rec in records:
        rid = rec["id"]
        text = rec.get("sms_content", "")
        if not text:
            continue
        # 用缓存（内存或磁盘）
        if rid in _embedding_cache:
            vec = _embedding_cache[rid]
        else:
            vec = get_embedding(text)
            _embedding_cache[rid] = vec
            cache_dirty = True
        user_records.append((rid, text, rec.get("fraud_type", ""), vec))

    if cache_dirty:
        _save_disk_cache()
    _index_records[user_id] = user_records
    _index_built[user_id] = True


def search(query: str, top_k: int = 3, user_id: int = 0) -> list[dict]:
    """
    语义检索：返回与 query 最相似的 top_k 条历史诈骗案例（按 user_id 隔离）。
    返回 [{id, sms_content, fraud_type, similarity}]
    """
    build_index(user_id)
    user_records = _index_records.get(user_id, [])
    if not user_records:
        return []

    query_vec = get_embedding(query)
    scored = []
    for rid, text, ftype, vec in user_records:
        sim = cosine_similarity(query_vec, vec)
        scored.append({"id": rid, "sms_content": text, "fraud_type": ftype, "similarity": round(sim, 4)})

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:top_k]


def format_rag_context(results: list[dict]) -> str:
    """
    将检索结果格式化为 LLM prompt 的上下文段落。
    """
    if not results:
        return ""
    lines = ["[Relevant historical fraud cases for reference:]"]
    for i, r in enumerate(results, 1):
        lines.append(f"  Case {i} (type={r['fraud_type']}, similarity={r['similarity']:.2f}): {r['sms_content'][:200]}")
    return "\n".join(lines)


def get_rag_status(user_id: int = 0) -> dict:
    """返回 RAG 引擎状态，供前端展示（按 user_id 隔离）"""
    build_index(user_id)
    # 检测 embedding 模型可用性
    test_vec = _ollama_embed("test", EMBED_MODEL)
    embed_available = test_vec is not None
    embed_model = EMBED_MODEL if embed_available else "TF-IDF fallback"
    if not embed_available:
        test_vec2 = _ollama_embed("test", FALLBACK_EMBED_MODEL)
        if test_vec2 is not None:
            embed_model = FALLBACK_EMBED_MODEL
            embed_available = True
    return {
        "enabled": True,
        "index_size": len(_index_records),
        "embed_model": embed_model,
        "embed_available": embed_available,
        "all_local": True,
    }


def invalidate_cache():
    """新增举报后调用，强制下次检索时重建索引"""
    global _index_built
    _index_built = False


if __name__ == "__main__":
    print("=== RAG Engine Test ===")
    status = get_rag_status()
    print(f"Status: {status}")
    print()
    results = search("您涉嫌洗钱，请转账到安全账户", top_k=3)
    for r in results:
        print(f"  [{r['similarity']:.3f}] {r['fraud_type']}: {r['sms_content'][:80]}...")
