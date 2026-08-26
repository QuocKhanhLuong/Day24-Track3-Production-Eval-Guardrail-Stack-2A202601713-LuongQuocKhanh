from __future__ import annotations

"""Phase B: LLM-as-Judge — pairwise, swap-and-average, Cohen κ, bias analysis."""

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HUMAN_LABELS_PATH, JUDGE_MODEL, OPENAI_API_KEY, TEST_SET_PATH


@dataclass
class JudgeResult:
    question: str
    answer_a: str
    answer_b: str
    winner_pass1: str
    winner_pass2: str
    final_winner: str
    reasoning_pass1: str
    reasoning_pass2: str
    position_consistent: bool
    scores_pass1: dict = field(default_factory=dict)
    scores_pass2: dict = field(default_factory=dict)


def _clamp_score(value) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value))


def _normalise_judge_payload(payload: dict) -> dict:
    winner = str(payload.get("winner", "tie")).strip()
    if winner not in {"A", "B", "tie"}:
        winner = "tie"
    reasoning = str(payload.get("reasoning", "")).strip()
    if winner != "tie" and not reasoning:
        reasoning = "Winner selected from accuracy, completeness and conciseness criteria."
    raw_scores = payload.get("scores", {})
    if not isinstance(raw_scores, dict):
        raw_scores = {}
    return {
        "winner": winner,
        "reasoning": reasoning,
        "scores": {
            "A": _clamp_score(raw_scores.get("A", 0.5)),
            "B": _clamp_score(raw_scores.get("B", 0.5)),
        },
    }


@lru_cache(maxsize=128)
def pairwise_judge(question: str, answer_a: str, answer_b: str) -> dict:
    """Compare A vs B using accuracy, completeness and conciseness.

    If no API key is available, return an explicit tie instead of faking a model
    preference; this keeps unit tests deterministic while real lab runs use the LLM.
    The small cache avoids paying for identical repeated judge calls in tests.
    """
    if not OPENAI_API_KEY:
        return {
            "winner": "tie",
            "reasoning": "No OPENAI_API_KEY; pairwise comparison was not executed.",
            "scores": {"A": 0.5, "B": 0.5},
        }

    prompt = f"""Bạn là expert đánh giá chất lượng câu trả lời RAG.

Câu hỏi: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Đánh giá dựa trên 3 tiêu chí: độ chính xác, đầy đủ, súc tích.
Không ưu tiên câu trả lời vì vị trí hoặc độ dài.
Không yêu cầu giải thích dài nếu câu trả lời ngắn đã trả lời đúng toàn bộ phần được hỏi.
Chỉ trả JSON theo schema:
{{"winner":"A|B|tie","reasoning":"giải thích ngắn gọn","scores":{{"A":0.0,"B":0.0}}}}
"""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là evaluator độc lập cho RAG. Chỉ trả JSON hợp lệ; "
                        "không thiên vị vị trí hoặc verbosity."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        return _normalise_judge_payload(payload)
    except Exception as exc:
        return {
            "winner": "tie",
            "reasoning": f"Judge API unavailable: {type(exc).__name__}",
            "scores": {"A": 0.5, "B": 0.5},
        }


def swap_and_average(question: str, answer_a: str, answer_b: str) -> JudgeResult:
    """Judge twice with A/B order swapped and only accept a consistent winner."""
    pass1 = pairwise_judge(question, answer_a, answer_b)
    pass2_raw = pairwise_judge(question, answer_b, answer_a)

    swap_map = {"A": "B", "B": "A", "tie": "tie"}
    winner_pass2 = swap_map[pass2_raw["winner"]]
    position_consistent = pass1["winner"] == winner_pass2
    final_winner = pass1["winner"] if position_consistent else "tie"

    raw_scores2 = pass2_raw.get("scores", {})
    pass2_reasoning = pass2_raw.get("reasoning", "")
    if pass2_reasoning:
        pass2_reasoning = (
            "[raw swapped order: A=original B, B=original A] " + pass2_reasoning
        )

    return JudgeResult(
        question=question,
        answer_a=answer_a,
        answer_b=answer_b,
        winner_pass1=pass1["winner"],
        winner_pass2=winner_pass2,
        final_winner=final_winner,
        reasoning_pass1=pass1.get("reasoning", ""),
        reasoning_pass2=pass2_reasoning,
        position_consistent=position_consistent,
        scores_pass1=pass1.get("scores", {}),
        scores_pass2={
            "A": _clamp_score(raw_scores2.get("B", 0.5)),
            "B": _clamp_score(raw_scores2.get("A", 0.5)),
        },
    )


def cohen_kappa(judge_labels: list[int], human_labels: list[int]) -> float:
    """Compute Cohen's κ for two binary label lists."""
    if len(judge_labels) != len(human_labels):
        raise ValueError("judge_labels and human_labels must have equal length")
    if not judge_labels:
        return 0.0
    if any(label not in {0, 1} for label in judge_labels + human_labels):
        raise ValueError("Cohen kappa labels must be binary 0/1")

    n = len(judge_labels)
    p_o = sum(j == h for j, h in zip(judge_labels, human_labels)) / n
    p_j1 = judge_labels.count(1) / n
    p_h1 = human_labels.count(1) / n
    p_e = p_j1 * p_h1 + (1 - p_j1) * (1 - p_h1)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if judge_labels == human_labels else 0.0
    kappa = (p_o - p_e) / (1.0 - p_e)
    return max(-1.0, min(1.0, float(kappa)))


def bias_report(judge_results: list[JudgeResult]) -> dict:
    """Measure position inconsistency and preference for the longer winning answer."""
    total = len(judge_results)
    if total == 0:
        return {
            "total_judged": 0,
            "position_bias_rate": 0.0,
            "position_bias_count": 0,
            "verbosity_bias": 0.0,
            "verbosity_details": {
                "a_wins_a_longer": 0,
                "b_wins_b_longer": 0,
                "total_decisive": 0,
            },
            "interpretation": "No judge results available.",
        }

    position_bias_count = sum(not result.position_consistent for result in judge_results)
    position_bias_rate = position_bias_count / total

    a_wins_a_longer = sum(
        result.final_winner == "A" and len(result.answer_a) > len(result.answer_b)
        for result in judge_results
    )
    b_wins_b_longer = sum(
        result.final_winner == "B" and len(result.answer_b) > len(result.answer_a)
        for result in judge_results
    )
    decisive = sum(result.final_winner != "tie" for result in judge_results)
    verbosity_bias = (
        (a_wins_a_longer + b_wins_b_longer) / decisive if decisive else 0.0
    )

    if position_bias_rate > 0.3:
        interpretation = "Position bias đáng kể; giữ swap-and-average trong CI."
    elif verbosity_bias > 0.6:
        interpretation = "Position bias thấp nhưng verbosity bias đáng lo ngại."
    else:
        interpretation = "Judge tương đối ổn định trên các cặp đã kiểm tra."

    return {
        "total_judged": total,
        "position_bias_rate": round(position_bias_rate, 3),
        "position_bias_count": position_bias_count,
        "verbosity_bias": round(verbosity_bias, 3),
        "verbosity_details": {
            "a_wins_a_longer": a_wins_a_longer,
            "b_wins_b_longer": b_wins_b_longer,
            "total_decisive": decisive,
        },
        "interpretation": interpretation,
    }


def _binary_quality_judge(
    question: str, model_answer: str, reference_answer: str
) -> tuple[int, str]:
    """Judge whether one model answer is acceptable against a reference answer."""
    if not OPENAI_API_KEY:
        return 0, "No OPENAI_API_KEY; binary quality judge not executed."

    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Bạn là evaluator RAG. So model_answer với reference_answer. "
                        "Chấm label=1 nếu model_answer trả lời đúng toàn bộ thông tin mà câu hỏi yêu cầu; "
                        "label=0 nếu sai, thiếu chi tiết quyết định được hỏi, dùng policy cũ hoặc mâu thuẫn reference. "
                        "Không phạt câu trả lời chỉ vì ngắn hơn reference. Không yêu cầu giải thích phép tính, "
                        "nguồn hoặc chi tiết phụ nếu câu hỏi không yêu cầu và kết quả cốt lõi đã đúng. "
                        "Chỉ trả JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\nModel answer: {model_answer}\n\n"
                        f"Reference answer: {reference_answer}\n\n"
                        'Return {"label":0|1,"reasoning":"..."}.'
                    ),
                },
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        label = int(payload.get("label", 0))
        if label not in {0, 1}:
            label = 0
        return label, str(payload.get("reasoning", "")).strip()
    except Exception as exc:
        return 0, f"Judge API unavailable: {type(exc).__name__}"


def _build_pairwise_cases(
    human_data: list[dict], references: dict[int, str], demo_result: JudgeResult
) -> list[JudgeResult]:
    """Build five real pairwise cases for bias measurement.

    Keep the canonical current-vs-old-policy demo, then add four cases grounded in
    the human-labelled set. Candidate/reference orientation alternates so the
    report is not confounded by always placing the longer reference in one slot.
    """
    results = [demo_result]
    for idx, item in enumerate(human_data[:4]):
        qid = int(item["question_id"])
        candidate = str(item["model_answer"])
        reference = references.get(qid, "")
        if not reference:
            continue

        if idx % 2 == 0:
            answer_a, answer_b = candidate, reference
        else:
            answer_a, answer_b = reference, candidate

        results.append(
            swap_and_average(str(item["question"]), answer_a, answer_b)
        )

    if len(results) < 5:
        raise RuntimeError(
            f"Need at least 5 pairwise cases for bias analysis, got {len(results)}"
        )
    return results[:5]


def _write_bias_report(
    kappa: float,
    bias: dict,
    labelled_rows: list[dict],
    pairwise_results: list[JudgeResult] | None = None,
    path: str = "analysis/bias_report.md",
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if kappa > 0.8:
        agreement = "almost perfect"
    elif kappa > 0.6:
        agreement = "substantial"
    else:
        agreement = "moderate-or-lower"

    lines = [
        "# Phase B — LLM-as-Judge Bias Report",
        "",
        f"- Cohen's κ: **{kappa:.3f}** ({agreement})",
        f"- Pairwise cases: **{bias['total_judged']}**",
        f"- Position bias rate: **{bias['position_bias_rate']:.3f}**",
        f"- Verbosity bias: **{bias['verbosity_bias']:.3f}**",
        f"- Interpretation: {bias['interpretation']}",
        "",
        "## Human vs judge labels",
        "",
        "| QID | Human | Judge | Match | Judge reasoning |",
        "|---:|---:|---:|:---:|---|",
    ]
    for row in labelled_rows:
        reasoning = row["judge_reasoning"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['question_id']} | {row['human_label']} | {row['judge_label']} | "
            f"{'yes' if row['human_label'] == row['judge_label'] else 'no'} | {reasoning[:180]} |"
        )

    if pairwise_results:
        lines += [
            "",
            "## Pairwise swap-and-average cases",
            "",
            "`winner_pass2` below is already mapped back to the original A/B space.",
            "The pass-2 reasoning keeps an explicit raw-swapped-order note for auditability.",
            "",
            "| # | Question | Pass 1 | Pass 2 mapped | Final | Position consistent |",
            "|---:|---|:---:|:---:|:---:|:---:|",
        ]
        for idx, result in enumerate(pairwise_results, start=1):
            question = result.question.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {idx} | {question[:120]} | {result.winner_pass1} | "
                f"{result.winner_pass2} | {result.final_winner} | "
                f"{'yes' if result.position_consistent else 'no'} |"
            )

    lines += [
        "",
        "## Bias interpretation",
        "",
        "Swap-and-average converts pass 2 back to the original A/B space before consensus. "
        "A disagreement is recorded as a tie instead of silently trusting the first position. "
        "Verbosity bias is reported separately because a longer answer can still be wrong. "
        "The metric is computed over five pairwise cases rather than a single demo case.",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    q = "Nhân viên được nghỉ bao nhiêu ngày phép năm?"
    answer_a = "Nhân viên được nghỉ 15 ngày phép năm theo chính sách v2024 hiện hành."
    answer_b = "Theo quy định, nhân viên có 12 ngày phép hàng năm."
    demo_result = swap_and_average(q, answer_a, answer_b)

    with open(HUMAN_LABELS_PATH, encoding="utf-8") as f:
        human_data = json.load(f)
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        test_set = json.load(f)
    references = {int(item["id"]): str(item["ground_truth"]) for item in test_set}

    pairwise_results = _build_pairwise_cases(human_data, references, demo_result)

    labelled_rows = []
    judge_labels: list[int] = []
    human_labels: list[int] = []
    for item in human_data:
        question_id = int(item["question_id"])
        judge_label, reasoning = _binary_quality_judge(
            str(item["question"]),
            str(item["model_answer"]),
            references.get(question_id, ""),
        )
        judge_labels.append(judge_label)
        human_labels.append(int(item["human_label"]))
        labelled_rows.append(
            {
                "question_id": question_id,
                "question": item["question"],
                "model_answer": item["model_answer"],
                "reference_answer": references.get(question_id, ""),
                "human_label": int(item["human_label"]),
                "judge_label": judge_label,
                "judge_reasoning": reasoning,
            }
        )

    kappa = cohen_kappa(judge_labels, human_labels)
    bias = bias_report(pairwise_results)

    os.makedirs("reports", exist_ok=True)
    report = {
        "model": JUDGE_MODEL,
        "kappa": round(kappa, 6),
        "human_labels": human_labels,
        "judge_labels": judge_labels,
        "labelled_cases": labelled_rows,
        "bias": bias,
        "pairwise_count": len(pairwise_results),
        "pairwise_cases": [asdict(result) for result in pairwise_results],
    }
    with open("reports/judge_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    _write_bias_report(kappa, bias, labelled_rows, pairwise_results)

    print(f"Pairwise demo final winner: {demo_result.final_winner}")
    print(f"Pairwise cases evaluated: {len(pairwise_results)}")
    print(f"Position-consistent cases: {sum(r.position_consistent for r in pairwise_results)}/{len(pairwise_results)}")
    print(f"Cohen's κ: {kappa:.3f}")
    print(f"Bias report: {bias}")
    print("Saved reports/judge_results.json and analysis/bias_report.md")


if __name__ == "__main__":
    main()
