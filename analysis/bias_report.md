# Phase B — LLM-as-Judge Bias Report

- Cohen's κ: **0.444** (moderate-or-lower)
- Pairwise cases: **5**
- Position bias rate: **0.200**
- Verbosity bias: **1.000**
- Interpretation: Position bias thấp nhưng verbosity bias đáng lo ngại.

## Human vs judge labels

| QID | Human | Judge | Match | Judge reasoning |
|---:|---:|---:|:---:|---|
| 1 | 1 | 0 | no | Model answer thiếu thông tin về việc nghỉ không trừ vào phép năm. |
| 5 | 0 | 0 | yes | Model answer không chính xác vì chỉ đề cập đến Giám đốc phòng ban, trong khi reference answer yêu cầu phê duyệt từ Tổng Giám đốc (CEO) cho đơn hàng trên 50 triệu VNĐ. |
| 12 | 1 | 0 | no | Model answer thiếu thông tin về việc nhân viên dưới 6 tháng được hưởng pro-rata theo số tháng làm việc thực tế. |
| 21 | 1 | 1 | yes | Model answer cung cấp đầy đủ thông tin về số ngày phép và khoảng lương cho nhân viên Senior, khớp với thông tin trong reference answer. |
| 23 | 1 | 1 | yes | Model answer correctly states that the employee must repay the full amount of 25 million due to not fulfilling the 1-year commitment. |
| 29 | 0 | 0 | yes | Model answer thiếu thông tin về sự phê duyệt của Kế toán trưởng và không cung cấp chi tiết về cách tính phí phạt cũng như thông tin về việc không được tạm ứng mới. |
| 33 | 1 | 0 | no | Model answer thiếu thông tin chi tiết về cách tính phụ cấp và số ngày phép, không nêu rõ các khoản phụ cấp cụ thể như trong reference answer. |
| 41 | 0 | 0 | yes | Model answer chỉ đề cập đến 12 ngày phép năm mà không cập nhật thông tin mới nhất theo chính sách v2024, trong khi reference answer nêu rõ rằng theo chính sách hiện hành là 15 ngày |
| 46 | 1 | 1 | yes | Model answer correctly states that probationary employees do not receive annual leave and must request unpaid leave if needed. |
| 50 | 0 | 0 | yes | Model answer sai vì cho phép sử dụng VPN cá nhân trong khi reference answer khẳng định rằng chính sách cấm sử dụng VPN cá nhân. |

## Pairwise swap-and-average cases

`winner_pass2` below is already mapped back to the original A/B space.
The pass-2 reasoning keeps an explicit raw-swapped-order note for auditability.

| # | Question | Pass 1 | Pass 2 mapped | Final | Position consistent |
|---:|---|:---:|:---:|:---:|:---:|
| 1 | Nhân viên được nghỉ bao nhiêu ngày phép năm? | A | A | A | yes |
| 2 | Nhân viên được nghỉ bao nhiêu ngày khi kết hôn? | B | B | B | yes |
| 3 | Muốn mua thiết bị trị giá 55 triệu cần ai phê duyệt? | A | A | A | yes |
| 4 | Thưởng Tết tối thiểu cho nhân viên chính thức có từ 6 tháng trở lên là bao nhiêu? | B | B | B | yes |
| 5 | Một nhân viên Senior có 9 năm thâm niên được nghỉ bao nhiêu ngày phép năm và lương trong khoảng nào? | tie | A | tie | no |

## Bias interpretation

Swap-and-average converts pass 2 back to the original A/B space before consensus. A disagreement is recorded as a tie instead of silently trusting the first position. Verbosity bias is reported separately because a longer answer can still be wrong. The metric is computed over five pairwise cases rather than a single demo case.
