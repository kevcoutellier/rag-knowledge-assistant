"""Hybrid retrieval: dense (ChromaDB) + sparse (BM25), fused with Reciprocal Rank Fusion.

Dense embeddings miss exact identifiers (error codes, product names); BM25 misses
paraphrases. RRF fusion gets the best of both without tuning score weights.
"""

from langchain_core.documents import Document

from .config import get_settings
from .vectorstore import get_vectorstore

_RRF_K = 60  # standard RRF constant


def retrieve(question: str, k: int | None = None) -> list[Document]:
    s = get_settings()
    k = k or s.retrieval_k
    fetch_k = max(k * 3, 10)

    store = get_vectorstore()
    dense_hits = store.similarity_search(question, k=fetch_k)

    sparse_hits = _bm25_search(question, fetch_k)

    return _rrf_fuse(dense_hits, sparse_hits)[:k]


def _bm25_search(question: str, k: int) -> list[Document]:
    """BM25 over the full collection. Fine for corpora that fit in memory;
    swap for a real sparse index (e.g. Elasticsearch) beyond ~100k chunks."""
    store = get_vectorstore()
    data = store._collection.get(include=["documents", "metadatas"])
    if not data["documents"]:
        return []

    from rank_bm25 import BM25Okapi

    corpus = data["documents"]
    bm25 = BM25Okapi([doc.lower().split() for doc in corpus])
    scores = bm25.get_scores(question.lower().split())
    ranked = sorted(range(len(corpus)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        Document(page_content=corpus[i], metadata=data["metadatas"][i] or {})
        for i in ranked
        if scores[i] > 0
    ]


def _rrf_fuse(*result_lists: list[Document]) -> list[Document]:
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = doc.metadata.get("chunk_id") or doc.page_content[:80]
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
            docs.setdefault(key, doc)
    ordered = sorted(scores, key=scores.get, reverse=True)  # type: ignore[arg-type]
    return [docs[key] for key in ordered]
