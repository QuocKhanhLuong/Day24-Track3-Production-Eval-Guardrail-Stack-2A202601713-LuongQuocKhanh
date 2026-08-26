# CI/CD Blueprint: RAG Eval + Guardrail Stack

**Sinh viên:** Lương Quốc Khánh  
**Ngày:** 2026-08-26

> Các số đo thực tế ở bảng cuối và latency table được `python src/phase_c_guard.py` cập nhật sau khi Phase A/B/C chạy xong.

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

| Layer | P50 | P95 | P99 | Budget |
|---|---:|---:|---:|---:|
| Presidio PII | generated at runtime | generated at runtime | generated at runtime | <10 ms |
| NeMo Input Rail | generated at runtime | generated at runtime | generated at runtime | <300 ms |
| **Total Guard** | generated at runtime | generated at runtime | generated at runtime | **<500 ms** |

## CI/CD Gates

```yaml
- name: RAGAS Quality Gate
  run: python src/phase_a_ragas.py
  env:
    MIN_FAITHFULNESS: 0.75

- name: Guardrail Gate
  run: pytest tests/test_phase_c.py -k test_adversarial_suite_pass_rate
  # lab pass >= 15/20; production target >= 18/20

- name: Latency Gate
  run: python src/phase_c_guard.py
  # total guard P95 < 500 ms
```

## Monitoring Dashboard

| Metric | Alert Threshold | Action |
|---|---|---|
| RAGAS faithfulness | < 0.70 | Inspect failure clusters and retrieval/generation evidence |
| Adversarial block rate | < 80% | Add regression attacks and review rails |
| Guard P95 latency | > 600 ms | Profile NeMo/API path, cache or scale |
| PII detected count | spike >10/hour | Security review |

## Kết quả thực tế từ Lab

| Metric | Kết quả |
|---|---|
| RAGAS avg_score (50q) | generated after Phase A |
| Worst metric | generated after Phase A |
| Dominant failure distribution | generated after Phase A |
| Cohen's κ | generated after Phase B |
| Adversarial pass rate | generated after Phase C |
| Guard P95 latency | generated after Phase C |

## Nhận xét & Cải tiến

Stack tách riêng chất lượng RAG, độ tin cậy của evaluator và safety guardrails. Presidio xử lý PII cục bộ trước khi request đi sâu vào hệ thống, còn NeMo xử lý policy-level attacks, jailbreak và off-topic input. LLM judge được chạy theo swap-and-average để quan sát position bias thay vì dùng một lượt gọi như ground truth. Với production thật, eval set cần được version hóa, failure cases phải được thêm lại thành regression tests, và latency của NeMo/API cần được theo dõi liên tục theo P95/P99.
