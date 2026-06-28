"""
检索模块：问题向量化 → ChromaDB 搜索 → 返回 Top-K 结果
"""
from app.config import (
    CHROMA_CLIENT,
    EMBEDDING_CLIENT,
    EMBEDDING_MODEL,
    TOP_K,
)


def _embed(text: str) -> list[float]:
    resp = EMBEDDING_CLIENT.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """搜索知识库中最相关的文本块"""
    col = CHROMA_CLIENT.get_or_create_collection(name="knowledge_base")

    # 先看 collection 是否为空
    try:
        count = col.count()
    except Exception:
        return []
    if count == 0:
        return []

    qvec = _embed(question)
    results = col.query(
        query_embeddings=[qvec],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[dict] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for i, doc in enumerate(docs):
        meta = metas[i] if metas and i < len(metas) else {}
        dist = dists[i] if dists and i < len(dists) else 0
        chunks.append({
            "content": doc,
            "source": (meta or {}).get("source", "unknown"),
            "score": round(1 - dist, 4),  # 余弦距离 → 相似度
        })

    return chunks
