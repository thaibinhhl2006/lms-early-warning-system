### Ngưỡng chính (LightGBM, bộ 23) — quy tắc F1 tối đa trên OOF
- *T4 — mốc đoán bừa: F1 nếu cảnh báo tất cả = 0.6115; AP ngẫu nhiên = 0.4404*
- **T4**: ngưỡng 0.34 (vùng F1 gần tối đa 0.29–0.38). F1 0.6133 → 0.6666; Recall 0.5580 → 0.7944; Precision 0.6809 → 0.5742; cảnh báo 36.1% → 60.9%; bỏ sót 4,291 → 1,996 lượt, cảnh báo nhầm 2,539 → 5,718 lượt. Kiểm tra fold giữ lại: ngưỡng 0.33–0.34, ∆F1 +0.0520 ± 0.0120, cải thiện 5/5 fold.
- *T8 — mốc đoán bừa: F1 nếu cảnh báo tất cả = 0.5899; AP ngẫu nhiên = 0.4184*
- **T8**: ngưỡng 0.33 (vùng F1 gần tối đa 0.29–0.38). F1 0.6366 → 0.6785; Recall 0.5661 → 0.7791; Precision 0.7272 → 0.6010; cảnh báo 32.6% → 54.2%; bỏ sót 3,850 → 1,960 lượt, cảnh báo nhầm 1,885 → 4,591 lượt. Kiểm tra fold giữ lại: ngưỡng 0.31–0.35, ∆F1 +0.0405 ± 0.0104, cải thiện 5/5 fold.
- *T12 — mốc đoán bừa: F1 nếu cảnh báo tất cả = 0.5717; AP ngẫu nhiên = 0.4003*
- **T12**: ngưỡng 0.35 (vùng F1 gần tối đa 0.30–0.39). F1 0.6530 → 0.6863; Recall 0.5740 → 0.7399; Precision 0.7572 → 0.6399; cảnh báo 30.3% → 46.3%; bỏ sót 3,508 → 2,142 lượt, cảnh báo nhầm 1,516 → 3,429 lượt. Kiểm tra fold giữ lại: ngưỡng 0.34–0.36, ∆F1 +0.0318 ± 0.0066, cải thiện 5/5 fold.
- *T16 — mốc đoán bừa: F1 nếu cảnh báo tất cả = 0.5524; AP ngẫu nhiên = 0.3816*
- **T16**: ngưỡng 0.35 (vùng F1 gần tối đa 0.30–0.41). F1 0.6837 → 0.7077; Recall 0.6051 → 0.7412; Precision 0.7859 → 0.6771; cảnh báo 29.4% → 41.8%; bỏ sót 3,006 → 1,970 lượt, cảnh báo nhầm 1,255 → 2,690 lượt. Kiểm tra fold giữ lại: ngưỡng 0.33–0.36, ∆F1 +0.0222 ± 0.0093, cải thiện 5/5 fold.
- *T24 — mốc đoán bừa: F1 nếu cảnh báo tất cả = 0.5138; AP ngẫu nhiên = 0.3457*
- **T24**: ngưỡng 0.38 (vùng F1 gần tối đa 0.32–0.46). F1 0.7429 → 0.7510; Recall 0.6568 → 0.7303; Precision 0.8550 → 0.7729; cảnh báo 26.6% → 32.7%; bỏ sót 2,237 → 1,758 lượt, cảnh báo nhầm 726 → 1,399 lượt. Kiểm tra fold giữ lại: ngưỡng 0.38–0.43, ∆F1 +0.0063 ± 0.0039, cải thiện 5/5 fold.

Toàn bộ 4 mô hình × 5 mốc × 5 fold: cải thiện F1 so với 0,5 ở 99/100 lần kiểm tra trên fold giữ lại.
Ngưỡng F1 tối đa của 4 mô hình nằm trong khoảng 0.32–0.40.