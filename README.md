# Cảnh báo sớm sinh viên có nguy cơ trên dữ liệu LMS (OULAD)

Mã nguồn của đề tài Project I (IT3150), Trường Công nghệ Thông tin và Truyền thông,
Đại học Bách khoa Hà Nội: **Phân tích dữ liệu học tập và dự đoán sớm kết quả học tập của
sinh viên trên nền tảng LMS**.

- Sinh viên thực hiện: Nguyễn Thái Bình (202416136)
- Giảng viên hướng dẫn: Nguyễn Thị Thu Giang

## Tóm tắt

Đề tài xây dựng mô hình cảnh báo sinh viên có nguy cơ không đạt (Fail) hoặc rút học phần
(Withdrawn) trên bộ dữ liệu công khai Open University Learning Analytics Dataset (OULAD),
tại năm mốc dự đoán: tuần 4, 8, 12, 16 và 24 của học phần. Quy trình được thiết kế để
không rò rỉ thông tin:

- đặc trưng tại mỗi mốc chỉ được tính từ các sự kiện xảy ra trước ngày chốt;
- dữ liệu được chia Train/Test theo sinh viên (80/20), kiểm định chéo 5 fold theo nhóm;
- mọi lựa chọn (mô hình, siêu tham số, ngưỡng cảnh báo) được thực hiện trên Train,
  tập Test chỉ được dùng một lần sau khi thiết kế đã cố định.

Kết quả chính trên tập Test (LightGBM đã tinh chỉnh, ngưỡng chọn theo F1 trên Train):

| Mốc | F1 Risk [KTC 95%] | Recall | Precision | AP | % cảnh báo |
|---|---|---|---|---|---|
| Tuần 4 | 0,668 [0,653; 0,682] | 0,790 | 0,578 | 0,726 | 61% |
| Tuần 8 | 0,683 [0,668; 0,698] | 0,779 | 0,608 | 0,768 | 55% |
| Tuần 12 | 0,687 [0,671; 0,702] | 0,731 | 0,648 | 0,785 | 46% |
| Tuần 16 | 0,701 [0,684; 0,717] | 0,727 | 0,677 | 0,805 | 42% |
| Tuần 24 | 0,753 [0,735; 0,769] | 0,720 | 0,788 | 0,860 | 32% |

## Cấu trúc thư mục

```
.
├── README.md
├── LICENSE
├── .gitignore
└── oulad_project/
    ├── requirements.txt
    ├── *.ipynb                  10 notebook, chạy theo thứ tự ở bảng bên dưới
    ├── modeling.ipynb           khung ban đầu; các notebook dùng làm tệp đối chiếu SHA-256
    ├── src/                     module Python dùng chung cho các notebook
    │   ├── modeling_pipeline.py     đọc dữ liệu, chia fold, pipeline tiền xử lý
    │   ├── export_*.py              xuất bộ dữ liệu 23/20 đặc trưng cho mô hình
    │   ├── *_experiment.py          thí nghiệm Logistic Regression, Random Forest, nhị phân
    │   └── validate_*.py, run_*.py  kiểm tra kết quả và chạy lại notebook tự động
    ├── data/
    │   ├── README.md            cách tải OULAD và sinh lại dữ liệu
    │   ├── raw/                 7 file CSV gốc của OULAD (tự tải, không có trong Git)
    │   ├── preprocessed/        dữ liệu theo mốc; chỉ lưu metadata chia tập trong Git
    │   └── modeling/            dữ liệu đưa vào mô hình (sinh lại khi chạy)
    ├── models/                  mô hình đã huấn luyện (sinh lại khi chạy, không có trong Git)
    └── report/
        ├── tables/              bảng kết quả, tiền tố theo bước (ví dụ 8_9_*)
        └── figures/             hình kết quả
```

## Cài đặt

Yêu cầu Python 3.11. Các lệnh dưới đây chạy trên Windows PowerShell từ thư mục gốc
của repo; trên macOS/Linux thay `.venv\Scripts\python.exe` bằng `.venv/bin/python`.

```powershell
cd oulad_project
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sau đó tải dữ liệu OULAD theo hướng dẫn trong [`oulad_project/data/README.md`](oulad_project/data/README.md).

## Chạy lại thực nghiệm

Mở JupyterLab từ thư mục `oulad_project` và chạy lần lượt các notebook theo thứ tự dưới
đây (mỗi notebook đọc kết quả của các bước trước):

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

| Bước | Notebook / script | Nội dung | Kết quả chính |
|---|---|---|---|
| 1 | `preprocess.ipynb` | Khám phá, đánh giá chất lượng, xây dựng đặc trưng theo mốc | `data/preprocessed/`, bảng `2_*`, `3_*` |
| 2 | `modeling_prep.ipynb` | Chia Train/Test theo sinh viên, 5 fold, chọn đặc trưng | `data/modeling/`, bảng `4_*` |
| 3 | `.venv\Scripts\python.exe -X utf8 src/export_feature_comparison.py` | Xuất hai bộ 23 và 20 đặc trưng cho Train | `data/modeling/feature_comparison/` |
| 4 | `logistic_regression.ipynb` | Logistic Regression, bài toán bốn lớp | bảng `5_*` |
| 5 | `random_forest.ipynb` | Random Forest, bài toán bốn lớp | bảng `6_*` |
| 6 | `binary_risk_classification.ipynb` | So sánh bốn lớp và nhị phân (Risk/Non-risk) | bảng `7_*` |
| 7 | `model_comparison_week8.ipynb` | So sánh bốn mô hình, hai bộ đặc trưng | bảng `8_1`–`8_6` |
| 8 | `hyperparameter_tuning.ipynb` | Tinh chỉnh XGBoost và LightGBM trên lưới | bảng `8_12_*` |
| 9 | `threshold_selection.ipynb` | Chọn ngưỡng theo F1, cố định thiết kế | bảng `8_7_*`, `8_8_final_design.json` |
| 10 | `final_test_evaluation.ipynb` | Đánh giá một lần trên Test, bootstrap, permutation importance | bảng `8_9_*`–`8_11_*` |
| 11 | `test_inclusion_comparison.ipynb` | Phân tích đối chứng: đưa Test vào huấn luyện | bảng `8_13_*` |

Bước 8 chạy lâu nhất (20 cấu hình × 25 lượt cho mỗi mô hình boosting). Mọi bước có yếu
tố ngẫu nhiên dùng seed 42.

## Môi trường đã kiểm thử

Windows 10 64-bit, Python 3.11.16, không dùng GPU. Phiên bản thư viện được ghi cố định
trong `oulad_project/requirements.txt`.

## Dữ liệu và giấy phép

- Dữ liệu: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning
  Analytics dataset*. Scientific Data, 4, 170171. https://doi.org/10.1038/sdata.2017.171
  (giấy phép CC BY 4.0). Repo không phân phối lại dữ liệu gốc.
- Mã nguồn: giấy phép MIT, xem [`LICENSE`](LICENSE).
