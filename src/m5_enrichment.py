from __future__ import annotations

"""Module 5: lightweight chunk enrichment with OpenAI/local fallback."""

import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY


@dataclass
class EnrichedChunk:
    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str


def _fallback_summary(text: str) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    return " ".join(sentences[:2]) if sentences else text.strip()


def _fallback_questions(text: str, n: int = 3) -> list[str]:
    lines = [x.strip().strip("#>*- ") for x in text.splitlines() if len(x.strip()) > 10]
    return [f"Thông tin nào được nêu về: {' '.join(line.split()[:14])}?" for line in lines[:n]]


def _fallback_metadata(text: str) -> dict:
    lowered = text.lower()
    category = "hr" if any(k in lowered for k in ["nghỉ", "lương", "nhân viên", "phụ cấp", "thử việc"]) else "policy"
    return {"topic": "general", "entities": [], "category": category, "language": "vi"}


def _client():
    if not OPENAI_API_KEY:
        return None
    from openai import OpenAI
    return OpenAI(api_key=OPENAI_API_KEY)


def enrich_chunks(chunks: list[dict], methods: list[str] | None = None) -> list[EnrichedChunk]:
    methods = methods or ["combined"]
    client = _client()
    output: list[EnrichedChunk] = []
    for i, chunk in enumerate(chunks):
        text = str(chunk["text"])
        meta = dict(chunk.get("metadata", {}))
        source = str(meta.get("source", ""))
        summary = _fallback_summary(text)
        questions = _fallback_questions(text)
        context = f"Trích từ tài liệu {source}." if source else "Đoạn trích từ tài liệu chính sách nội bộ."
        auto_meta = _fallback_metadata(text)
        if client is not None:
            try:
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Tóm tắt ngắn đoạn HR policy sau trong 1-2 câu."},
                        {"role": "user", "content": text},
                    ],
                    temperature=0,
                    max_tokens=120,
                )
                candidate = (resp.choices[0].message.content or "").strip()
                if candidate:
                    summary = candidate
            except Exception as exc:
                print(f"  ⚠️ Enrichment API fallback: {exc}")
        output.append(EnrichedChunk(
            original_text=text,
            enriched_text=f"{context}\n\n{text}",
            summary=summary,
            hypothesis_questions=questions,
            auto_metadata={**auto_meta, **meta},
            method="+".join(methods),
        ))
        if (i + 1) % 10 == 0 or i + 1 == len(chunks):
            print(f"  Enriched {i + 1}/{len(chunks)} chunks...", flush=True)
    return output


def summarize_chunk(text: str) -> str:
    return _fallback_summary(text)


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    return _fallback_questions(text, n_questions)


def contextual_prepend(text: str, document_title: str = "") -> str:
    return f"Trích từ tài liệu {document_title}.\n\n{text}" if document_title else text


def extract_metadata(text: str) -> dict:
    return _fallback_metadata(text)
