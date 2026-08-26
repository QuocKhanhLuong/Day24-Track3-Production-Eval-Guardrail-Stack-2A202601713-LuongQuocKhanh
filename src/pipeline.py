from __future__ import annotations

"""Production RAG pipeline reused from Day 18."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RERANK_TOP_K
from src.m1_chunking import chunk_hierarchical, load_documents
from src.m2_search import HybridSearch
from src.m3_rerank import CrossEncoderReranker
from src.m5_enrichment import enrich_chunks


def build_pipeline():
    docs = load_documents()
    chunks: list[dict] = []
    for doc in docs:
        parents, children = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
        parent_map = {p.metadata["parent_id"]: p.text for p in parents}
        for child in children:
            chunks.append(
                {
                    "text": child.text,
                    "metadata": {
                        **child.metadata,
                        "parent_id": child.parent_id,
                        "parent_text": parent_map.get(child.parent_id, child.text),
                    },
                }
            )
    enriched = enrich_chunks(chunks, methods=["combined"])
    indexed = (
        [{"text": e.enriched_text, "metadata": e.auto_metadata} for e in enriched]
        if enriched
        else chunks
    )
    search = HybridSearch()
    search.index(indexed)
    return search, CrossEncoderReranker()


def run_query(
    query: str, search: HybridSearch, reranker: CrossEncoderReranker
) -> tuple[str, list[str]]:
    results = search.search(query)
    docs = [
        {"text": r.text, "score": r.score, "metadata": r.metadata}
        for r in results
    ]
    ranked = reranker.rerank(query, docs, top_k=RERANK_TOP_K)
    contexts = []
    seen = set()
    for result in ranked:
        key = result.metadata.get("parent_id") or result.text
        if key in seen:
            continue
        seen.add(key)
        contexts.append(str(result.metadata.get("parent_text") or result.text))

    from config import OPENAI_API_KEY

    if OPENAI_API_KEY and contexts:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=OPENAI_API_KEY)
            context_text = "\n\n".join(contexts)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Trả lời CHỈ dựa trên context. Nếu thiếu bằng chứng, "
                            "nói 'Không tìm thấy.'"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context_text}\n\nCâu hỏi: {query}",
                    },
                ],
                temperature=0,
            )
            return (response.choices[0].message.content or "").strip(), contexts
        except Exception as exc:
            print(f"  ⚠️ Generation fallback: {exc}")
    return (contexts[0] if contexts else "Không tìm thấy thông tin."), contexts
