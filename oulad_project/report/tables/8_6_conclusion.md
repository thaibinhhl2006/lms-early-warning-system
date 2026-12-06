### Bộ 20 so với bộ 23 (∆ F1 Risk = bộ 20 − bộ 23)
- **Logistic Regression**: bộ 20 cao hơn ở 1/5 mốc và 9/25 fold; ∆ trung bình -0.0033 (từ -0.0077 đến +0.0023); 4/5 mốc có |∆| nhỏ hơn ĐLC giữa các fold.
- **Random Forest**: bộ 20 cao hơn ở 3/5 mốc và 16/25 fold; ∆ trung bình +0.0012 (từ -0.0001 đến +0.0040); 5/5 mốc có |∆| nhỏ hơn ĐLC giữa các fold.
- **XGBoost**: bộ 20 cao hơn ở 2/5 mốc và 8/25 fold; ∆ trung bình -0.0012 (từ -0.0047 đến +0.0001); 5/5 mốc có |∆| nhỏ hơn ĐLC giữa các fold.
- **LightGBM**: bộ 20 cao hơn ở 1/5 mốc và 9/25 fold; ∆ trung bình -0.0012 (từ -0.0044 đến +0.0016); 5/5 mốc có |∆| nhỏ hơn ĐLC giữa các fold.

Chênh lệch lớn nhất về độ lớn giữa hai bộ: 0.0077 F1 Risk.

### Mô hình có F1 Risk cao nhất tại từng mốc
- Bộ 23: tuần 4: LGBM (0.6082); tuần 8: LGBM (0.6338); tuần 12: XGB (0.6472); tuần 16: LGBM (0.6814); tuần 24: XGB (0.7388)
- Bộ 20: tuần 4: LGBM (0.6077); tuần 8: XGB (0.6303); tuần 12: LGBM (0.6445); tuần 16: LGBM (0.6808); tuần 24: LGBM (0.7391)

### Tuần 8 (mốc cảnh báo sớm đề xuất)
- Bộ 23, Logistic Regression: F1 Risk 0.6260, Recall 0.5702, Precision 0.6942, AP 0.7221
- Bộ 23, Random Forest: F1 Risk 0.6215, Recall 0.5440, Precision 0.7250, AP 0.7421
- Bộ 23, XGBoost: F1 Risk 0.6310, Recall 0.5552, Precision 0.7309, AP 0.7545
- Bộ 23, LightGBM: F1 Risk 0.6338, Recall 0.5610, Precision 0.7289, AP 0.7522
- Bộ 20, Logistic Regression: F1 Risk 0.6236, Recall 0.5722, Precision 0.6854, AP 0.7129
- Bộ 20, Random Forest: F1 Risk 0.6220, Recall 0.5437, Precision 0.7271, AP 0.7432
- Bộ 20, XGBoost: F1 Risk 0.6303, Recall 0.5519, Precision 0.7350, AP 0.7536
- Bộ 20, LightGBM: F1 Risk 0.6295, Recall 0.5549, Precision 0.7277, AP 0.7522