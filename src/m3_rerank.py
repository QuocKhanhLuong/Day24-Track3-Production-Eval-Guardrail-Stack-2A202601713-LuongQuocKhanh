from __future__ import annotations

"""Module 3: Cross-encoder reranking with deterministic fallback."""

import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class _LexicalFallbackReranker:
    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))

    def predict(self, pairs: list[tuple[str, str]]):
        values = []
        for query, doc in pairs:
            q, d = self._tokens(query), self._tokens(doc)
            values.append(len(q & d) / max(len(q), 1) if q and d else 0.0)
        return values


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except Exception as exc:
                print(f"  ⚠️ CrossEncoder unavailable, lexical fallback: {exc}")
                self._model = _LexicalFallbackReranker()
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        if not documents or top_k <= 0:
            return []
        model = self._load_model()
        scores = list(model.predict([(query, d["text"]) for d in documents]))
        ranked = sorted(zip(scores, documents), key=lambda x: float(x[0]), reverse=True)[:top_k]
        return [
            RerankResult(
                text=doc["text"], original_score=float(doc.get("score", 0.0)),
                rerank_score=float(score), metadata=dict(doc.get("metadata", {})), rank=i,
            )
            for i, (score, doc) in enumerate(ranked)
        ]


class FlashrankReranker:
    def __init__(self):
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        try:
            from flashrank import Ranker, RerankRequest
            if self._model is None:
                self._model = Ranker()
            passages = [{"id": i, "text": d["text"], "meta": d.get("metadata", {})} for i, d in enumerate(documents)]
            raw = self._model.rerank(RerankRequest(query=query, passages=passages))[:top_k]
            out = []
            for rank, item in enumerate(raw):
                doc = documents[int(item.get("id", rank))]
                out.append(RerankResult(doc["text"], float(doc.get("score", 0)), float(item.get("score", 0)), dict(doc.get("metadata", {})), rank))
            return out
        except Exception:
            return []
