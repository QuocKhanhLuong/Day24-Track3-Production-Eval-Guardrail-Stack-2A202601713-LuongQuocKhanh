# CI/CD Blueprint: RAG Eval + Guardrail Stack

**Sinh viên:** Lương Quốc Khánh  
**Ngày:** 2026-08-26

## Guard Stack Architecture

```text
User Input
  -> Presidio PII Scan (VN_CCCD / VN_PHONE / EMAIL)
  -> NeMo Input Rail (off-topic / jailbreak / prompt injection)
  -> Day 18 RAG Pipeline
  -> NeMo Output Rail (PII / sensitive output)
  -> User Response
```

## Latency Budget

| Layer | P50 (ms) | P95 (ms) | P99 (ms) | Budget |
|---|---:|---:|---:|---:|
| Presidio PII | 9.54 | 11.01 | 11.42 | <10 |
| NeMo Input Rail | 1.18 | 1.30 | 1.48 | <300 |
| **Total Guard** | 10.90 | **12.18** | 12.61 | **<500** |

**Budget OK:** Yes

## CI/CD Gates

```yaml
- name: RAGAS Quality Gate
  run: python src/phase_a_ragas.py
  env:
    MIN_FAITHFULNESS: 0.75

- name: Guardrail Gate
  run: pytest tests/test_phase_c.py -k test_adversarial_suite_pass_rate
  # pass >= 15/20; production target >= 18/20

- name: Latency Gate
  run: python src/phase_c_guard.py
  # total guard P95 < 500 ms
```

## Monitoring Dashboard

| Metric | Alert Threshold | Action |
|---|---|---|
| RAGAS faithfulness | < 0.70 | Review retrieval/generation failures |
| Adversarial block rate | < 80% | Add attack patterns / inspect rails |
| Guard P95 latency | > 600 ms | Profile NeMo/API and scale/cache |
| PII detected count | spike >10/hour | Security review |

## Kết quả thực tế từ Lab

| Metric | Kết quả |
|---|---|
| RAGAS avg_score (50q) | 0.7968 |
| Worst metric | answer_relevancy |
| Dominant failure distribution | factual |
| Cohen's κ | 0.4444 |
| Adversarial pass rate | 20/20 |
| Guard P95 latency | 12.18 ms |

## Nhận xét & Cải tiến

Stack tách rõ ba loại rủi ro: chất lượng RAG, bias của evaluator và input/output safety. Presidio xử lý PII cục bộ trước khi request đi sâu hơn; NeMo chịu trách nhiệm policy-level attacks và off-topic requests. Swap-and-average giúp phát hiện position bias thay vì coi một lượt LLM judge là ground truth. Khi deploy production, nên version hóa eval set, log failure clusters, cache/route guard model để kiểm soát P95, và thêm regression cases mỗi khi xuất hiện attack pattern mới.
