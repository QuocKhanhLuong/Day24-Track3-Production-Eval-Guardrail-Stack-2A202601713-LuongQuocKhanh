from __future__ import annotations

"""Module 2: Hybrid Search — BM25 + BGE-M3 dense retrieval + RRF."""

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BM25_TOP_K, COLLECTION_NAME, DENSE_TOP_K, EMBEDDING_DIM, EMBEDDING_MODEL,
    HYBRID_TOP_K, QDRANT_HOST, QDRANT_PORT,
)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str


def segment_vietnamese(text: str) -> str:
    try:
        from underthesea import word_tokenize
        return word_tokenize(text, format="text").replace("_", " ")
    except Exception:
        return text


class BM25Search:
    def __init__(self):
        self.documents: list[dict] = []
        self.bm25 = None

    def index(self, chunks: list[dict]) -> None:
        from rank_bm25 import BM25Okapi
        self.documents = list(chunks)
        tokens = [segment_vietnamese(c["text"]).lower().split() for c in self.documents]
        self.bm25 = BM25Okapi(tokens) if tokens else None

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        if self.bm25 is None or top_k <= 0:
            return []
        scores = self.bm25.get_scores(segment_vietnamese(query).lower().split())
        indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [
            SearchResult(self.documents[i]["text"], float(scores[i]), dict(self.documents[i].get("metadata", {})), "bm25")
            for i in indices if float(scores[i]) > 0
        ]


class DenseSearch:
    def __init__(self):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(EMBEDDING_MODEL)
        return self._encoder

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams
        self.client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        if not chunks:
            return
        vectors = self._get_encoder().encode([c["text"] for c in chunks], show_progress_bar=True)
        points = [
            PointStruct(id=i, vector=v.tolist(), payload={**c.get("metadata", {}), "text": c["text"]})
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        self.client.upsert(collection_name=collection, points=points, wait=True)

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        if top_k <= 0:
            return []
        vector = self._get_encoder().encode(query).tolist()
        response = self.client.query_points(collection_name=collection, query=vector, limit=top_k)
        results = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = str(payload.pop("text", ""))
            if text:
                results.append(SearchResult(text, float(point.score), payload, "dense"))
        return results


def _identity(result: SearchResult) -> tuple[str, str, str]:
    return str(result.metadata.get("source", "")), str(result.metadata.get("parent_id", "")), result.text


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    fused: dict[tuple[str, str, str], dict] = {}
    for results in results_list:
        for rank, result in enumerate(results):
            key = _identity(result)
            fused.setdefault(key, {"score": 0.0, "result": result})
            fused[key]["score"] += 1.0 / (k + rank + 1)
    ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    return [SearchResult(x["result"].text, float(x["score"]), dict(x["result"].metadata), "hybrid") for x in ranked]


class HybridSearch:
    def __init__(self):
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        return reciprocal_rank_fusion([
            self.bm25.search(query, BM25_TOP_K),
            self.dense.search(query, DENSE_TOP_K),
        ], top_k=top_k)
