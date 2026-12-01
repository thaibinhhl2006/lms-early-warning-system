# Báo cáo tiến độ tuần 6 — bản gửi giảng viên

Báo cáo ngày 22/11/2026 của Nguyễn Thái Bình (202416136), giảng viên hướng dẫn
Nguyễn Thị Thu Giang. PDF 9 trang, trình bày theo form tuần 5.

## Nội dung bản PDF

Báo cáo gồm bìa, mục lục, ba phần nội dung và một tài liệu tham khảo về OULAD.
Đã bỏ phụ lục A, tên biến lập trình và đường dẫn. Bốn nhãn kết quả, phương án
kiểm định và ý nghĩa các chỉ số được giải thích ngắn để đọc độc lập với mã nguồn.
Giữ nguyên số liệu thực nghiệm và bốn ảnh so sánh; các kết luận vẫn phân biệt
cải thiện Macro-F1 với khả năng phát hiện sinh viên nguy cơ.

## Biên dịch

Upload ZIP lên Overleaf, chọn `main.tex` và compiler **pdfLaTeX**.
Bảng, macro số liệu và hình đã có sẵn; không cần Python hoặc repository để biên dịch.
Trên máy cục bộ, chạy `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
ba lần, hoặc dùng `build.ps1`. Không dùng XeLaTeX.

## Bộ nguồn và kiểm chứng

- `main.tex`, `preamble.tex`, `sections/`: form và nội dung hiện tại; không có tệp phụ lục.
- `tables/`, `figures/`: sáu bảng sinh từ dữ liệu, 38 giá trị văn bản và bốn ảnh nguyên gốc.
- `data/`, `source_manifest.json`: nguồn tổng hợp và thông tin truy vết phục vụ người thực hiện; không hiển thị trong PDF.
- `scripts/prepare_tables.py`: tái tạo bảng, đối chiếu 100 bản ghi kiểm định RF/LR.
- `scripts/validate_report.py`: kiểm tra nguồn, số liệu, tham chiếu và PDF; cần repository và PyMuPDF.
- `scripts/package_report.py`: đóng gói PDF/ZIP sau khi kiểm tra đạt.
- `output/validation.json`, `output/package_validation.json`, `output/package_smoke_test.json`: kết quả kiểm tra cục bộ.

ZIP không chứa dữ liệu thô, OOF cấp lượt học, notebook hoặc sản phẩm biên dịch tạm.
Ảnh duyệt PDF hiện tại ở `output/preview_academic/`. Chi tiết kiểm tra trong `QUALITY_CHECKS.md`.
