# Hai bộ dữ liệu sau biến đổi — fit riêng từng fold

Đã thực hiện One-Hot, điền trung vị kèm cờ thiếu cho `late_submission_rate`,
log1p cho biến click, rồi StandardScaler cho các biến số. One-Hot và cờ nhị phân giữ nguyên.
Đây là đầu ra trước bước bộ phân loại; không huấn luyện lại Logistic Regression.

## Cấu trúc

```text
features_23/ hoặc features_20/
  week4/ hoặc week8/, week12/, week16/, week24/
    fold1/ đến fold5/
      fit.csv
      validation.csv
      transformer_parameters.json
```

Mỗi fold chỉ học trung vị, trung bình và độ lệch chuẩn từ `fit.csv` trước biến đổi;
các giá trị ấy được áp dụng nguyên cho validation của cùng fold.
Không có dữ liệu Test trong bộ xuất này.

## Cách đọc các cột

- 6 cột quản lý: `code_module`, `code_presentation`, `id_student`, `prediction_week`, `cutoff_day`, `fold`.
- Nhãn thật: `final_result`.
- Các cột còn lại là đầu vào số đã biến đổi. Đọc đúng danh sách `processed_features`
  trong `transformer_parameters.json`; không đưa ID, fold hoặc nhãn vào X.
- Bộ 23/20 gọi theo số đặc trưng gốc. Số cột đầu vào sau biến đổi đọc trong manifest,
  ở fold đầu tuần 8 lần lượt là 52/49; tổng số cột CSV tương ứng là 59/56.
- Giá trị số âm sau StandardScaler là bình thường: thấp hơn trung bình của phần fit.
- `fold` trong mỗi dòng vẫn là nhóm gốc của sinh viên. Thư mục `fold1/` nghĩa là
  lượt chạy dùng nhóm 1 để validation; file fit trong thư mục này chứa các nhóm 2–5.

## Sử dụng

```python
from pathlib import Path
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression

p = Path('data/modeling/feature_comparison_processed/features_20/week8/fold1')
info = json.loads((p / 'transformer_parameters.json').read_text(encoding='utf-8'))
fit = pd.read_csv(p / 'fit.csv')
validation = pd.read_csv(p / 'validation.csv')
columns = info['processed_features']
model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, class_weight=None, random_state=42)
model.fit(fit[columns], fit['final_result'])
prediction = model.predict(validation[columns])
```

Các file đã biến đổi: đưa trực tiếp vào bộ phân loại, không chạy lại One-Hot/log1p/Scaler.
Muốn kiểm định chéo phải lặp qua từng thư mục fold và dùng đúng cặp fit/validation của nó.
Không ghép tất cả file fit/validation thành một bảng để chia lại: cùng lượt học xuất hiện
trong nhiều file fit và các fold dùng tham số chuẩn hóa riêng.

Tổng cộng 100 file dữ liệu = 2 bộ × 5 tuần × 5 fold × 2 phần.
`dataset_summary.csv` ghi quy mô; `manifest.json` ghi hash, danh sách cột và các kiểm tra.
Các bộ trước biến đổi ở `../feature_comparison/` và các tệp cũ được giữ nguyên.
