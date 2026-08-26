# Phase A — Failure Cluster Analysis

## Scores by distribution

| Distribution | Count | Faithfulness | Answer relevancy | Context precision | Context recall | Avg |
|---|---:|---:|---:|---:|---:|---:|
| factual | 20 | 0.883 | 0.787 | 0.925 | 0.900 | 0.874 |
| multi_hop | 20 | 0.431 | 0.669 | 0.908 | 0.787 | 0.699 |
| adversarial | 10 | 0.900 | 0.754 | 0.967 | 0.650 | 0.818 |

## Failure matrix

| Worst metric | factual | multi_hop | adversarial |
|---|---:|---:|---:|
| faithfulness | 3 | 13 | 1 |
| context_recall | 1 | 2 | 8 |
| context_precision | 3 | 1 | 0 |
| answer_relevancy | 13 | 4 | 1 |

## Insight

Distribution 'factual' có nhiều failure nhất; 'answer_relevancy' là worst metric xuất hiện nhiều nhất. Suggested fix: Improve prompt template.

## Bottom 10

1. **Q39 [multi_hop]** — avg=0.1250, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
2. **Q50 [adversarial]** — avg=0.3333, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
3. **Q9 [factual]** — avg=0.3750, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
4. **Q33 [multi_hop]** — avg=0.3750, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
5. **Q5 [factual]** — avg=0.3883, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
6. **Q26 [multi_hop]** — avg=0.5236, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
7. **Q21 [multi_hop]** — avg=0.5833, worst=answer_relevancy. Answer doesn't match question → Improve prompt template
8. **Q22 [multi_hop]** — avg=0.5833, worst=answer_relevancy. Answer doesn't match question → Improve prompt template
9. **Q24 [multi_hop]** — avg=0.5838, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
10. **Q31 [multi_hop]** — avg=0.6220, worst=faithfulness. LLM hallucinating → Tighten system prompt, lower temperature
