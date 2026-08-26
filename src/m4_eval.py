from __future__ import annotations

"""Module 4: RAGAS evaluation reused from Day 18."""

import json
import math
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH

METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _empty_eval() -> dict:
    return {m: 0.0 for m in METRIC_NAMES} | {"per_question": []}


def evaluate_ragas(questions: list[str], answers: list[str], contexts: list[list[str]], ground_truths: list[str]) -> dict:
    lengths = {len(questions), len(answers), len(contexts), len(ground_truths)}
    if len(lengths) != 1:
        raise ValueError("questions, answers, contexts and ground_truths must be parallel lists")
    if not questions:
        return _empty_eval()
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
        df = result.to_pandas()
        per_question: list[EvalResult] = []
        for _, row in df.iterrows():
            row_contexts = row.get("contexts", [])
            if not isinstance(row_contexts, list):
                row_contexts = list(row_contexts) if row_contexts is not None else []
            per_question.append(EvalResult(
                question=str(row.get("question", "")), answer=str(row.get("answer", "")),
                contexts=[str(x) for x in row_contexts], ground_truth=str(row.get("ground_truth", "")),
                faithfulness=_safe_float(row.get("faithfulness", 0.0)),
                answer_relevancy=_safe_float(row.get("answer_relevancy", 0.0)),
                context_precision=_safe_float(row.get("context_precision", 0.0)),
                context_recall=_safe_float(row.get("context_recall", 0.0)),
            ))
        aggregate = {m: _safe_float(df[m].mean()) if m in df.columns and len(df) else 0.0 for m in METRIC_NAMES}
        aggregate["per_question"] = per_question
        return aggregate
    except Exception as exc:
        print(f"  ⚠️ RAGAS evaluation failed; returning safe fallback: {exc}")
        return _empty_eval()


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    tree = {
        "faithfulness": ("Generation không bám evidence.", "Siết grounded prompt và kiểm tra evidence."),
        "answer_relevancy": ("Answer lệch intent.", "Rút gọn prompt và thêm regression test."),
        "context_precision": ("Retriever kéo chunk rác.", "Tăng reranking hoặc metadata/version filter."),
        "context_recall": ("Thiếu evidence cần thiết.", "Kiểm tra chunking, retrieval và metadata/version."),
    }
    ranked = []
    for item in eval_results:
        scores = {m: _safe_float(getattr(item, m)) for m in METRIC_NAMES}
        avg = sum(scores.values()) / 4
        worst = min(scores, key=scores.get)
        diag, fix = tree[worst]
        ranked.append({"question": item.question, "average_score": round(avg, 6), "worst_metric": worst, "diagnosis": diag, "suggested_fix": fix})
    return sorted(ranked, key=lambda r: r["average_score"])[:bottom_n]


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json") -> None:
    report = {"aggregate": {k: _safe_float(v) for k, v in results.items() if k != "per_question"}, "failures": failures}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
