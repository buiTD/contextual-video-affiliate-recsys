# Known Limitations (công khai — bắt buộc)

> Nguyên tắc: mọi tuyên bố phải tương xứng cỡ mẫu. File này liệt kê các giới hạn đã biết để
> không claim vượt bằng chứng. Cập nhật mỗi khi cắt giảm scope hoặc phát hiện giới hạn mới.

1. **Contextual bridging chỉ Directional** (live N=40 kịch bản). Public benchmark không exercise
   được đóng góp latent-intent/bridge-copy; chỉ validate machinery xếp hạng generic.
2. **Temporal grounding N=25 video**, nhãn 2 người (có κ) nhưng vẫn nhỏ → Hit@±2s CI rộng.
3. **Bandit reward sau propensity-weight không bị chặn [0,1]** → ellipsoid LinUCB là xấp xỉ;
   `√(u_shared + u_cluster)` cộng hai phương sai là heuristic (dữ liệu chồng nhau → tương quan).
4. **OPE trên KuaiRec dense là direct eval** (biết mọi reward, không cần propensity). IPS/DR trên
   benchmark chạy với logging policy giả lập ε-greedy → semi-synthetic estimator-validation,
   không phải regret thật.
5. **LTR live là demo-scale** (1200 cặp, regularization mạnh: num_leaves=7, min_child_samples=25).
   Sức mạnh thật chứng minh trên benchmark generic, không suy ra cho production.
6. **Free tier:** Supabase 500MB (1 cột halfvec + parquet offload ~240MB), HF Spaces ngủ 48h,
   Colab ngắt phiên (checkpoint xuyên phiên), Render 512MB (ưu tiên HF 16GB).
7. **Ngôn ngữ:** live tiếng Việt + benchmark tiếng Anh; cross-encoder baseline BẮT BUỘC multilingual
   để không dựng strawman yếu.
8. **φ5 (multi-interest) time-decay phi dừng có chủ đích** → giám sát PSI, không chỉ parity giá trị.
9. **Clipped IPS / SNIPS cố ý chấp nhận bias nhỏ** để giảm variance → KHÔNG gọi là "unbiased".
10. **HNSW ở N=500 không phải bằng chứng latency:** EXPLAIN ANALYZE cho thấy planner chọn exact
    scan (btree category + top-N heapsort), không dùng HNSW. `match_products` ép
    `enable_indexscan = off` để hợp đồng exact-KNN parity không phụ thuộc lựa chọn của planner.
    SQL path đo được **60.3 ms** cho 84 candidate (free tier) ≫ mục tiêu p95 server <40 ms →
    retrieval serving bắt buộc in-RAM; RPC SQL chỉ dùng cho parity/offline. HNSW chỉ thực sự
    có ý nghĩa ở 50k (v3). pgvector lưu float32 nên parity SQL ↔ NumPy lệch ~5e-7, không bit-exact.
11. **40 golden scripts (24 dev / 16 test) chưa enrich latent-intent** → cột latent trong DB là
    NULL. Mọi ablation raw-vs-enriched trên golden phải chạy arm raw cho tới khi enrich xong.
12. **Profile EMA có thể thiếu một event dưới contention hiếm:** `/feedback` log event qua RPC
    trước rồi mới cập nhật profile; nếu `apply_event` vượt retry (5 conflict đồng thời) hoặc DB
    lỗi, event vẫn nằm trong `interaction_logs` nhưng EMA thiếu tới khi replay (N35) dựng lại
    profile. API trả 503 kèm detail "event logged but profile update failed; replay repairs"
    để ops biết; replay là đường sửa chính thức, không retry feedback (sẽ nhận logged=false).

## Scope cuts (nếu tràn giờ)
- Temporal video engine có thể hạ xuống 5 video demo.
- 50k catalog có thể hạ 10k.
- Mọi sự cắt giảm ghi tại đây, KHÔNG cắt phần thống kê trung thực.