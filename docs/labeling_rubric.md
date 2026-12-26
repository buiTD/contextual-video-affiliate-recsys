# Labeling Rubric (Golden Set + Temporal)

> Viết TRƯỚC khi gán nhãn và trước khi chạy hệ thống (tránh confirmation bias).

## Phân mức liên quan cho Golden Set (rel ∈ {0, 1, 2})
- **2** — Sản phẩm giải quyết đúng nhu cầu ngầm của kịch bản, đúng phân khúc giá/ngữ cảnh.
- **1** — Liên quan một phần (đúng ngành nhưng lệch ngữ cảnh/giá, hoặc thay thế hợp lý).
- **0** — Không liên quan / sai nhu cầu.

## Ví dụ minh họa (rel ∈ {0, 1, 2})
Giả sử kịch bản tiếng Việt nói về *"học đọc sách hiệu quả cho người mới / tiết kiệm"* (sản phẩm catalog tiếng Anh):
- **2** — Sách kỹ năng đọc, ghi chú hoặc phương pháp học đúng nhu cầu và tầm giá phổ thông (ví dụ sách phương pháp học/đọc giá khoảng \$10–\$15).
- **1** — Sách cùng ngành nhưng lệch nhu cầu cụ thể (ví dụ tiểu thuyết hoặc sách học thuật quá chuyên sâu), hoặc sản phẩm thay thế hợp lý (ví dụ sổ ghi chú).
- **0** — Không liên quan / sai nhu cầu (ví dụ sản phẩm khác ngành không giải quyết vấn đề trong kịch bản, hoặc cùng ngành nhưng hoàn toàn lệch chủ đề).

## Quy trình
- TREC Blind Pooling: gộp Top-10 của nhiều biến thể thuật toán, ẩn nguồn gốc trước khi gán nhãn.
- Gán nhãn độc lập lần 2 trên tập con → Quadratic Weighted Cohen's κ.
- Kịch bản golden phải DISJOINT với 50 kịch bản Feed.

## Temporal Grounding (25 video)
- **2 người gán nhãn độc lập** khoảng [t_true_start, t_true_end] cho mỗi (video, product).
- Báo cáo κ cho nhãn temporal; bất đồng → thảo luận thống nhất hoặc loại ca đó.
- Nguồn video công khai/hợp lệ thuộc 6 ngành (ghi nguồn tại benchmark_protocol.md).

## TODO
- [ ] Chốt ngưỡng rating/co-purchase cho benchmark relevance (sau spike).
- [x] Thêm ví dụ minh họa cho mỗi mức rel.
