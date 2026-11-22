# Hai bộ dữ liệu so sánh 23 và 20 đặc trưng

Mỗi dòng là một lượt học. Các dòng được gán Train/fold theo `id_student` từ chương 4.
Hai bộ có cùng lượt học, thứ tự dòng, nhãn, fold và giá trị của các cột dùng chung.

| Thư mục | Đặc trưng đầu vào | Metadata | Nhãn | Tổng số cột CSV |
| --- | ---: | ---: | ---: | ---: |
| `features_23/` | 23 | 6 | 1 | 30 |
| `features_20/` | 20 | 6 | 1 | 27 |

Mỗi thư mục có `week4_train.csv`, `week8_train.csv`, `week12_train.csv`,
`week16_train.csv`, `week24_train.csv`. Đây chỉ là Train; Test vẫn giữ riêng ở vị trí cũ.

## Cách đọc cột

- Khóa lượt học: `code_module`, `code_presentation`, `id_student`.
- Metadata khác: `prediction_week`, `cutoff_day`, `fold`.
- Nhãn cần dự đoán: `final_result`.
- Đặc trưng đưa vào mô hình: lấy đúng danh sách `feature_sets` trong `manifest.json`.
- Bộ 20 bỏ `avg_clicks_per_day`, `imd_band_missing`, `gender` so với bộ 23.

**Giá trị trước biến đổi:** chưa One-Hot, điền thiếu, log1p hoặc StandardScaler.
Giá trị thiếu của `late_submission_rate` được giữ nguyên có chủ đích.
Pipeline sẽ thực hiện các phép biến đổi trong từng fold khi huấn luyện.
Không dùng toàn bộ 30/27 cột làm X: phải loại metadata và nhãn bằng `make_xy`.
Không tạo một bảng đã chuẩn hóa chung cho tất cả fold, vì trung vị/trung bình/độ lệch
chuẩn phải được học từ phần fit của từng fold.

## Ví dụ sử dụng từ thư mục oulad_project

```python
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, 'src')
import modeling_pipeline as mp
import logistic_experiment as le

folder = Path('data/modeling/feature_comparison')
manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
feature_set = '23'  # đổi thành '20' để đọc phương án còn lại
train = pd.read_csv(folder / f'features_{feature_set}/week8_train.csv')
X, y = mp.make_xy(train, manifest['feature_sets'][feature_set])
splits = mp.cv_splits(train)
model = le.build_logistic(manifest['feature_sets'][feature_set])
```

Các bản nguồn, notebook và báo cáo cũ được giữ nguyên. `dataset_summary.csv` liệt kê
quy mô từng tệp; `manifest.json` lưu vai trò cột, hash nguồn/đầu ra và trạng thái kiểm tra.
