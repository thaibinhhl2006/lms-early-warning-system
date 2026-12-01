BÁO CÁO TIẾN ĐỘ PROJECT I — TUẦN 7
Ngày báo cáo: 30/11/2026 (Asia/Bangkok)
Sinh viên: Nguyễn Thái Bình — MSSV 202416136
GVHD: Nguyễn Thị Thu Giang

BIÊN DỊCH ĐỘC LẬP TRÊN OVERLEAF
Tải ZIP lên Overleaf, chọn main.tex làm Main document và pdfLaTeX làm compiler.
Các bảng, macro số liệu và bốn hình đã được đóng gói sẵn. Không cần Python,
notebook, dữ liệu OULAD, tài khoản ngoài hoặc repository để biên dịch PDF.
Không dùng XeLaTeX. Nếu biên dịch cục bộ, chạy pdfLaTeX ba lần để ổn định mục lục.

CẤU TRÚC
main.tex, preamble.tex, sections/: nội dung và form kế thừa trực tiếp tuần 6.
tables/: bảng và macro số liệu, sinh từ CSV thực nghiệm đã lưu.
figures/: hai hình gốc sao chép nguyên byte; hai hình bổ sung từ kết quả có sẵn.
data/: nguồn tổng hợp và metadata để truy vết; không chứa OOF cấp lượt học.
source_manifest.json: nguồn, hash, thông tin kế thừa form và kiểm tra bảo vệ tệp cũ.
scripts/: công cụ phục vụ người thực hiện; không cần chạy trên Overleaf.

QUY ƯỚC HỌC THUẬT
F1 Risk là chỉ số chính để diễn giải theo yêu cầu của báo cáo; không thay đổi
thí nghiệm, ngưỡng hay chọn lại mô hình bằng Test. Số sau dấu ± là ĐLC mẫu
của năm fold (ddof=1), không phải khoảng tin cậy. Đường PR và ma trận nhầm lẫn
được ghi rõ là OOF gộp. AP trong chú giải đường PR là AP OOF gộp, khác AP
trung bình các fold. Chênh lệch ghép cặp được tính LightGBM trừ XGBoost.
Chưa kiểm định ý nghĩa thống kê. Chưa đánh giá Test độc lập.

TÁI TẠO TRONG REPOSITORY
Từ thư mục repository, dùng Python của môi trường dự án:
  python oulad_project/report/latex_week7/scripts/prepare_tables.py
  python oulad_project/report/latex_week7/scripts/compile_report.py
  python oulad_project/report/latex_week7/scripts/validate_report.py
Các bước này không huấn luyện mô hình. prepare_tables.py và validate_report.py
cần repository cùng kết quả thực nghiệm hiện có; không phải bước biên dịch Overleaf.
Chỉ đóng gói sau khi đã duyệt trực quan PDF và ghi trạng thái duyệt đúng hash PDF.

KIỂM CHỨNG BÀN GIAO
output/validation.json: nguồn, số liệu, font, khổ trang, tham chiếu và dàn trang.
output/preview/: ảnh render mọi trang để duyệt trực quan.
output/package_validation.json: CRC ZIP, biên dịch ZIP độc lập, đối chiếu văn bản
và ảnh render với PDF bàn giao. output/ chỉ giữ trong bộ nguồn cục bộ, không đưa vào ZIP.
