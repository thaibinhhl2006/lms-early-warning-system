**Phương án:** LightGBM, bộ 23 đặc trưng, ngưỡng chọn theo F1 tối đa trên OOF; đối chiếu XGBoost. Phương án chốt lúc 2026-12-06T15:08:13.064047+00:00, SHA-256 57b690416e26…

### Kết quả Test của mô hình chính
- **T4** (n = 5,486, Risk 44.5%): ngưỡng 0.34. F1 Risk 0.6678 [0.6525; 0.6815] (ở 0,5: 0.6136; cảnh báo tất cả: 0.6160); Recall 0.7903 [0.7733; 0.8065] (0,5: 0.5524); Precision 0.5782 [0.5602; 0.5946] (0,5: 0.6900); AP 0.7260 (ngẫu nhiên: 0.4451); Balanced Accuracy 0.6639 (ngẫu nhiên: 0,5); cảnh báo 60.8%; bỏ sót 512, cảnh báo nhầm 1,408. CV fold giữ lại: F1 0.6652 ± 0.0043.
- **T8** (n = 5,306, Risk 42.6%): ngưỡng 0.33. F1 Risk 0.6832 [0.6681; 0.6982] (ở 0,5: 0.6425; cảnh báo tất cả: 0.5976); Recall 0.7793 [0.7624; 0.7961] (0,5: 0.5683); Precision 0.6082 [0.5909; 0.6268] (0,5: 0.7389); AP 0.7683 (ngẫu nhiên: 0.4261); Balanced Accuracy 0.7033 (ngẫu nhiên: 0,5); cảnh báo 54.6%; bỏ sót 499, cảnh báo nhầm 1,135. CV fold giữ lại: F1 0.6771 ± 0.0016.
- **T12** (n = 5,150, Risk 40.9%): ngưỡng 0.35. F1 Risk 0.6871 [0.6708; 0.7022] (ở 0,5: 0.6498; cảnh báo tất cả: 0.5801); Recall 0.7315 [0.7119; 0.7487] (0,5: 0.5689); Precision 0.6477 [0.6278; 0.6675] (0,5: 0.7576); AP 0.7853 (ngẫu nhiên: 0.4085); Balanced Accuracy 0.7283 (ngẫu nhiên: 0,5); cảnh báo 46.1%; bỏ sót 565, cảnh báo nhầm 837. CV fold giữ lại: F1 0.6848 ± 0.0079.
- **T16** (n = 4,982, Risk 38.9%): ngưỡng 0.35. F1 Risk 0.7014 [0.6844; 0.7173] (ở 0,5: 0.6845; cảnh báo tất cả: 0.5597); Recall 0.7273 [0.7066; 0.7467] (0,5: 0.6074); Precision 0.6772 [0.6563; 0.6978] (0,5: 0.7840); AP 0.8050 (ngẫu nhiên: 0.3886); Balanced Accuracy 0.7535 (ngẫu nhiên: 0,5); cảnh báo 41.7%; bỏ sót 528, cảnh báo nhầm 671. CV fold giữ lại: F1 0.7060 ± 0.0053.
- **T24** (n = 4,706, Risk 35.3%): ngưỡng 0.38. F1 Risk 0.7529 [0.7351; 0.7687] (ở 0,5: 0.7398; cảnh báo tất cả: 0.5215); Recall 0.7205 [0.6979; 0.7414] (0,5: 0.6500); Precision 0.7884 [0.7672; 0.8082] (0,5: 0.8584); AP 0.8598 (ngẫu nhiên: 0.3527); Balanced Accuracy 0.8075 (ngẫu nhiên: 0,5); cảnh báo 32.2%; bỏ sót 464, cảnh báo nhầm 321. CV fold giữ lại: F1 0.7492 ± 0.0087.

### LightGBM so với XGBoost trên Test (ngưỡng chọn; khoảng tin cậy của chênh lệch LightGBM − XGBoost)
- T4: ∆F1 [-0.0032; +0.0079]
- T8: ∆F1 [-0.0059; +0.0053]
- T12: ∆F1 [-0.0065; +0.0057]
- T16: ∆F1 [-0.0058; +0.0067]
- T24: ∆F1 [-0.0059; +0.0069]

### Recall theo nhãn gốc (Test, ngưỡng chọn, mô hình chính)
- T4: Fail 79.8% (n=1,434); Withdrawn 77.9% (n=1,008)
- T8: Fail 78.5% (n=1,435); Withdrawn 76.9% (n=826)
- T12: Fail 74.8% (n=1,435); Withdrawn 69.7% (n=669)
- T16: Fail 73.2% (n=1,435); Withdrawn 71.3% (n=501)
- T24: Fail 72.2% (n=1,435); Withdrawn 71.1% (n=225)

### Nhóm đặc trưng quan trọng nhất (mức giảm AP khi xáo trộn cả nhóm)
- T4: Tương tác VLE (0.149) > Thông tin nền (0.112) > Bài nộp (0.071); 3 đặc trưng đầu: active_days, studied_credits, highest_education
- T8: Tương tác VLE (0.153) > Bài nộp (0.140) > Thông tin nền (0.096); 3 đặc trưng đầu: active_days, n_submissions_with_due_date, studied_credits
- T12: Bài nộp (0.224) > Tương tác VLE (0.100) > Thông tin nền (0.079); 3 đặc trưng đầu: n_submissions, active_days, late_submission_rate
- T16: Bài nộp (0.271) > Tương tác VLE (0.108) > Thông tin nền (0.062); 3 đặc trưng đầu: n_submissions, active_days, n_submissions_with_due_date
- T24: Bài nộp (0.363) > Tương tác VLE (0.088) > Thông tin nền (0.042); 3 đặc trưng đầu: n_submissions, active_days, n_submissions_with_due_date