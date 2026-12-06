### Tinh chỉnh nhẹ (Train CV, 20 cấu hình mỗi mô hình, chọn theo AP trung bình)
- **XGBoost**: cấu hình tốt nhất #3 hơn cơ sở +0.0006 AP, thắng 16/25 lượt → giữ cấu hình cơ sở (lợi ích dưới ngưỡng đã khai báo).
- **LightGBM**: cấu hình tốt nhất #5 hơn cơ sở +0.0035 AP, thắng 24/25 lượt → dùng cấu hình mới: {"n_estimators": 500, "learning_rate": 0.02, "num_leaves": 31, "max_depth": -1, "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 0.0}
- So sánh sau tinh chỉnh: AP XGBoost 0.7824, LightGBM 0.7841; XGBoost cao hơn ở 4/25 lượt.