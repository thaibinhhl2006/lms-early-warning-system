# Dữ liệu

Repo không chứa dữ liệu gốc của OULAD và các bộ dữ liệu sinh ra từ nó. Thư mục này chỉ
giữ cấu trúc và các file metadata nhỏ cần để tái lập đúng phép chia tập.

## 1. Tải dữ liệu gốc

Tải Open University Learning Analytics Dataset (OULAD) từ trang chính thức:
https://analyse.kmi.open.ac.uk/open_dataset (mô tả dữ liệu: Kuzilek và cộng sự, 2017,
https://doi.org/10.1038/sdata.2017.171; giấy phép CC BY 4.0).

Giải nén và đặt đủ 7 file CSV vào `data/raw/`:

```
data/raw/
├── assessments.csv
├── courses.csv
├── studentAssessment.csv
├── studentInfo.csv
├── studentRegistration.csv
├── studentVle.csv          (khoảng 433 MB)
└── vle.csv
```

## 2. Sinh lại dữ liệu trung gian

Chạy từ thư mục `oulad_project`, theo thứ tự ở README chính:

| Thư mục | Được tạo bởi | Nội dung |
|---|---|---|
| `preprocessed/oulad_week{4,8,12,16,24}.csv`, `student_base.csv` | `preprocess.ipynb` | Đặc trưng của từng lượt học tại mỗi mốc, chỉ tính từ sự kiện trước ngày chốt |
| `modeling/week{N}_train.csv`, `week{N}_test.csv`, `modeling_manifest.json` | `modeling_prep.ipynb` | Train/Test theo sinh viên, cột `fold` = 1..5 cho kiểm định chéo |
| `modeling/feature_comparison/` | `.venv\Scripts\python.exe -X utf8 src/export_feature_comparison.py` | Train với bộ 23 và bộ 20 đặc trưng |
| `modeling/final_test_23/` | `final_test_evaluation.ipynb` | Test với bộ 23 đặc trưng, dùng một lần ở bước đánh giá cuối |

## 3. Metadata được lưu trong Git

| File | Nội dung |
|---|---|
| `preprocessed/split_assignment.csv` | Mỗi sinh viên thuộc Train hay Test, và thuộc fold nào (seed 42) |
| `preprocessed/split_manifest.json` | Cấu hình và thống kê của phép chia |
| `preprocessed/feature_manifest.json` | Danh sách đặc trưng và ý nghĩa |
| `preprocessed/selected_features.json` | Danh sách đặc trưng được chọn cho mô hình |

Giữ các file này giúp phép chia Train/Test ở mọi lần chạy lại trùng với phép chia đã dùng
trong báo cáo, và cho phép kiểm tra rằng không sinh viên nào xuất hiện ở cả hai tập.
