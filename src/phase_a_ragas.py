from __future__ import annotations

"""Phase A: RAGAS production evaluation over 50 questions and 3 distributions."""

import json
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ANSWERS_PATH, TEST_SET_PATH

Distribution = str

DIAGNOSTIC_TREE = {
    "faithfulness": ("LLM hallucinating", "Tighten system prompt, lower temperature"),
    "context_recall": ("Missing relevant chunks", "Improve chunking or add BM25"),
    "context_precision": ("Too many irrelevant chunks", "Add reranking or metadata filter"),
    "answer_relevancy": ("Answer doesn't match question", "Improve prompt template"),
}


@dataclass
class RagasResult:
    question_id: int
    distribution: Distribution
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float

    @property
    def avg_score(self) -> float:
        return (
            self.faithfulness
            + self.answer_relevancy
            + self.context_precision
            + self.context_recall
        ) / 4

    @property
    def worst_metric(self) -> str:
        scores = {
            "faithfulness": self.faithfulness,
            "answer_relevancy": self.answer_relevancy,
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
        }
        return min(scores, key=scores.get)


def load_test_set_50q(path: str = TEST_SET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_answers(path: str = ANSWERS_PATH) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"answers_50q.json không tìm thấy tại {path}\n"
            "→ Chạy trước: python setup_answers.py"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def group_by_distribution(test_set: list[dict]) -> dict[str, list[dict]]:
    """Group the 50-question test set into factual, multi-hop and adversarial."""
    groups = {"factual": [], "multi_hop": [], "adversarial": []}
    for item in test_set:
        distribution = item.get("distribution")
        if distribution not in groups:
            raise ValueError(f"Unknown distribution: {distribution!r}")
        groups[distribution].append(item)
    return groups


def _metric_value(item, name: str) -> float:
    if isinstance(item, dict):
        value = item.get(name, 0.0)
    else:
        value = getattr(item, name, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def run_ragas_50q(answers: list[dict]) -> list[RagasResult]:
    """Run Day-18 evaluate_ragas and preserve each question's distribution."""
    try:
        from src.m4_eval import evaluate_ragas
    except ImportError as exc:
        raise RuntimeError("Không tìm thấy src/m4_eval.py từ Day 18") from exc

    if not answers:
        return []

    questions = [a["question"] for a in answers]
    answer_texts = [a["answer"] for a in answers]
    contexts = [a["contexts"] for a in answers]
    ground_truths = [a["ground_truth"] for a in answers]

    raw = evaluate_ragas(questions, answer_texts, contexts, ground_truths)
    per_question = raw.get("per_question", []) if isinstance(raw, dict) else []
    if len(per_question) != len(answers):
        raise RuntimeError(
            f"RAGAS returned {len(per_question)} per-question rows for {len(answers)} answers. "
            "Kiểm tra OPENAI_API_KEY/RAGAS output trước khi nộp."
        )

    results: list[RagasResult] = []
    for answer_item, metric_item in zip(answers, per_question):
        results.append(
            RagasResult(
                question_id=int(answer_item["id"]),
                distribution=str(answer_item["distribution"]),
                question=str(answer_item["question"]),
                answer=str(answer_item["answer"]),
                contexts=[str(c) for c in answer_item.get("contexts", [])],
                ground_truth=str(answer_item["ground_truth"]),
                faithfulness=_metric_value(metric_item, "faithfulness"),
                answer_relevancy=_metric_value(metric_item, "answer_relevancy"),
                context_precision=_metric_value(metric_item, "context_precision"),
                context_recall=_metric_value(metric_item, "context_recall"),
            )
        )
    return results


def bottom_10(results: list[RagasResult]) -> list[dict]:
    """Return up to 10 lowest-scoring questions with diagnosis and suggested fix."""
    output = []
    for rank, result in enumerate(sorted(results, key=lambda r: r.avg_score)[:10], start=1):
        diagnosis, suggested_fix = DIAGNOSTIC_TREE[result.worst_metric]
        output.append(
            {
                "rank": rank,
                "question_id": result.question_id,
                "distribution": result.distribution,
                "question": result.question,
                "avg_score": round(result.avg_score, 4),
                "worst_metric": result.worst_metric,
                "diagnosis": diagnosis,
                "suggested_fix": suggested_fix,
            }
        )
    return output


def cluster_analysis(results: list[RagasResult]) -> dict:
    """Build a 4x3 worst-metric/distribution failure matrix and a dominant insight."""
    matrix = {
        metric: {"factual": 0, "multi_hop": 0, "adversarial": 0}
        for metric in DIAGNOSTIC_TREE
    }
    for result in results:
        if result.distribution not in matrix[result.worst_metric]:
            raise ValueError(f"Unknown distribution: {result.distribution!r}")
        matrix[result.worst_metric][result.distribution] += 1

    distributions = ["factual", "multi_hop", "adversarial"]
    if results:
        dominant_distribution = max(
            distributions,
            key=lambda d: sum(matrix[m][d] for m in matrix),
        )
        dominant_metric = max(matrix, key=lambda m: sum(matrix[m].values()))
        insight = (
            f"Distribution '{dominant_distribution}' có nhiều failure nhất; "
            f"'{dominant_metric}' là worst metric xuất hiện nhiều nhất. "
            f"Suggested fix: {DIAGNOSTIC_TREE[dominant_metric][1]}."
        )
    else:
        dominant_distribution = "none"
        dominant_metric = "none"
        insight = "Chưa có RAGAS results để phân tích failure cluster."

    return {
        "matrix": matrix,
        "dominant_failure_distribution": dominant_distribution,
        "dominant_failure_metric": dominant_metric,
        "insight": insight,
    }


def save_phase_a_report(
    results: list[RagasResult], clusters: dict, path: str = "reports/ragas_50q.json"
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    per_distribution: dict[str, dict] = {}
    for distribution in ["factual", "multi_hop", "adversarial"]:
        subset = [r for r in results if r.distribution == distribution]
        if not subset:
            continue
        per_distribution[distribution] = {
            "count": len(subset),
            "faithfulness": round(sum(r.faithfulness for r in subset) / len(subset), 6),
            "answer_relevancy": round(sum(r.answer_relevancy for r in subset) / len(subset), 6),
            "context_precision": round(sum(r.context_precision for r in subset) / len(subset), 6),
            "context_recall": round(sum(r.context_recall for r in subset) / len(subset), 6),
            "avg_score": round(sum(r.avg_score for r in subset) / len(subset), 6),
        }

    report = {
        "total_questions": len(results),
        "per_distribution": per_distribution,
        "failure_clusters": clusters,
        "bottom_10": bottom_10(results),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Phase A report saved → {path}")


def _write_failure_analysis(report: dict, path: str = "analysis/failure_clusters.md") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    per_dist = report["per_distribution"]
    clusters = report["failure_clusters"]
    lines = [
        "# Phase A — Failure Cluster Analysis",
        "",
        "## Scores by distribution",
        "",
        "| Distribution | Count | Faithfulness | Answer relevancy | Context precision | Context recall | Avg |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in ["factual", "multi_hop", "adversarial"]:
        row = per_dist.get(d, {})
        if row:
            lines.append(
                f"| {d} | {row['count']} | {row['faithfulness']:.3f} | {row['answer_relevancy']:.3f} | "
                f"{row['context_precision']:.3f} | {row['context_recall']:.3f} | {row['avg_score']:.3f} |"
            )
    lines += ["", "## Failure matrix", "", "| Worst metric | factual | multi_hop | adversarial |", "|---|---:|---:|---:|"]
    for metric, counts in clusters["matrix"].items():
        lines.append(f"| {metric} | {counts['factual']} | {counts['multi_hop']} | {counts['adversarial']} |")
    lines += ["", "## Insight", "", clusters["insight"], "", "## Bottom 10", ""]
    for item in report["bottom_10"]:
        lines.append(
            f"{item['rank']}. **Q{item['question_id']} [{item['distribution']}]** — "
            f"avg={item['avg_score']:.4f}, worst={item['worst_metric']}. "
            f"{item['diagnosis']} → {item['suggested_fix']}"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    test_set = load_test_set_50q()
    groups = group_by_distribution(test_set)
    print(f"Loaded {len(test_set)} questions")
    for dist, questions in groups.items():
        print(f"  {dist}: {len(questions)} questions")

    answers = load_answers()
    results = run_ragas_50q(answers)
    clusters = cluster_analysis(results)
    save_phase_a_report(results, clusters)

    with open("reports/ragas_50q.json", encoding="utf-8") as f:
        report = json.load(f)
    _write_failure_analysis(report)

    print("\nBottom 10 worst questions:")
    for item in report["bottom_10"]:
        print(
            f"  #{item['rank']} [{item['distribution']}] {item['question'][:50]}... "
            f"avg={item['avg_score']:.3f} worst={item['worst_metric']}"
        )
    print(
        f"\nDominant failure: {clusters['dominant_failure_distribution']} / "
        f"{clusters['dominant_failure_metric']}"
    )
