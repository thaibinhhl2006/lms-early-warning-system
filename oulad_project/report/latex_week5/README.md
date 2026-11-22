# Báo cáo tiến độ tuần 5 — pdfLaTeX

Nguồn form: bản sao trực tiếp từ ZIP LaTeX tuần 4 do người dùng cung cấp,
đối chiếu với OULAD_Week4_pdfLaTeX_Overleaf__4_.pdf (18 trang).
Giữ nguyên package, macro, A4/lề, kiểu chữ, bảng, hình, header/footer và cách đánh số.
Preamble chỉ thay tiêu đề metadata PDF và nhãn tuần trong header.
Ngày báo cáo: 14/11/2026. Không sửa nguồn tuần 4.

## Overleaf

Upload ZIP dự án, chọn Main document `main.tex`, Compiler **pdfLaTeX**, rồi Recompile.
Các bảng đã sinh sẵn, mọi hình và dữ liệu tổng hợp cần thiết đã kèm; không cần Python,
không cần truy cập repository hoặc tải dữ liệu OULAD để biên dịch.

## Biên dịch tại máy

Chạy `pdflatex -interaction=nonstopmode -halt-on-error -file-line-error main.tex`
ba lần trong thư mục này, hoặc dùng `latexmk -pdf main.tex`.
Không dùng XeLaTeX; mẫu dùng T5, inputenc và babel-vietnamese.
Tái tạo bảng khi cần bằng `python scripts/prepare_tables.py` (thư viện chuẩn Python).

## Nội dung

- `main.tex`, `preamble.tex`, `sections/`: mã nguồn báo cáo.
- `tables/`: bảng LaTeX và macro số liệu được sinh từ CSV.
- `figures/`: bảy ảnh nguyên trạng từ thực nghiệm tuần 5.
- `data/`: bảng tổng hợp, kết quả từng fold và manifest thực nghiệm; không chứa Test hay bản ghi sinh viên.
- `source_manifest.json`: nguồn mẫu, hash PDF/ZIP tuần 4 và hash tài nguyên thực nghiệm.
- `output/`: PDF và kết quả kiểm tra cục bộ; không cần đưa vào ZIP Overleaf.

Không huấn luyện lại mô hình khi tạo báo cáo. Không bao gồm lý thuyết Softmax,
Cross-Entropy hay lặp lại phân tích lựa chọn đặc trưng chương 4.

## Trạng thái bản bàn giao

Đã biên dịch PDF 14 trang bằng pdfLaTeX, kiểm tra số liệu và duyệt trực quan.
Không ghi nhận lỗi font, tràn lề hoặc tham chiếu chưa xác định.
Hình được đặt tên hinh_1 đến hinh_7 để dùng đúng macro gốc tuần 4;
ánh xạ tới hình thực nghiệm và SHA-256 nằm trong source_manifest.json.
Xem QUALITY_CHECKS.md để biết phạm vi kiểm tra.
