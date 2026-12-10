# tests/test_rag_engine.py
# RAG 余弦相似度与用户隔离回归测试
import math

import rag_engine as rag


def test_cosine_identical_vectors():
    assert math.isclose(rag.cosine_similarity([1.0, 2.0], [1.0, 2.0]), 1.0)


def test_cosine_orthogonal_vectors():
    assert rag.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_cosine_zero_vector_is_safe():
    assert rag.cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_cosine_length_mismatch_is_safe():
    assert rag.cosine_similarity([1.0], [1.0, 0.0]) == 0.0


def test_search_orders_by_similarity_and_keeps_user_scope(monkeypatch):
    user_id = 71
    monkeypatch.setattr(rag, "build_index", lambda _user_id: None)
    monkeypatch.setattr(rag, "get_embedding", lambda _text: [1.0, 0.0])
    monkeypatch.setitem(rag._index_records, user_id, [
        (1, "lower similarity", "TypeA", [0.0, 1.0]),
        (2, "higher similarity", "TypeB", [2.0, 0.0]),
    ])
    monkeypatch.setitem(rag._index_records, user_id + 1, [
        (3, "another user's record", "TypeC", [1.0, 0.0]),
    ])

    results = rag.search("query", top_k=2, user_id=user_id)

    assert [item["id"] for item in results] == [2, 1]
    assert results[0]["similarity"] == 1.0
    assert results[1]["similarity"] == 0.0
    assert all(item["sms_content"] != "another user's record" for item in results)
