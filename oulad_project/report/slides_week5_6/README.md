# Slide báo cáo tiến độ tuần 5–6

Mẫu: slide Beamer 16:9 trong ZIP tuần 3–4 do người dùng cung cấp; giữ bìa trắng,
màu xanh–đỏ HUST, thông tin sinh viên và giảng viên. Nội dung được tổng hợp từ
báo cáo tuần 5 và 6 cùng bảng thực nghiệm trong dự án. Hai bộ dữ liệu là hai
biến thể đặc trưng 23/20 của cùng OULAD.

## Mở và chỉnh sửa

- `main.tex`: slide chính, 19 trang nội dung và 1 bìa; ghi chú trong `\note`.
- `speaker_notes.tex`: kịch bản báo cáo liền mạch; mỗi phần nêu kết quả, nhận xét và có câu dẫn sang slide tiếp theo.
- `speaker_script.json`: lời trình bày tiếp nối các tuần trước, tập trung vào so sánh và nhận xét từ hình; dòng nghiêng "Chỉ hình" chỉ dùng khi tập nói. Đồng bộ lại bằng `report/revise_speaker_notes.py` trong dự án.
- `figures/`: 9 biểu đồ, cả PDF vector và PNG; bìa lấy từ mẫu được cung cấp.
- `data/`: số liệu tổng hợp dùng để kiểm chứng; không chứa dữ liệu cá nhân OOF.
- `tables/`: bảng được sinh trực tiếp từ kết quả, không nhập số bằng tay.

Upload ZIP lên Overleaf, chọn `main.tex`, compiler **pdfLaTeX**, biên dịch hai lần.
Đổi main document thành `speaker_notes.tex` để biên dịch ghi chú thuyết trình.
Không cần Python để biên dịch hai PDF. Theme HUST rời là tùy chọn; bộ nguồn tự
chạy với giao diện dự phòng giống mẫu. `template_original_main.tex` chỉ giữ lại
mẫu gốc để đối chiếu, không chọn làm main document.

## Số liệu và phạm vi

Toàn bộ là CV 5 fold trên Train; chưa đánh giá Test. TB ± ĐLC mẫu giữa fold.
Chênh lệch ghép cặp được tính trong từng fold rồi mới tổng hợp. Ma trận dùng OOF
gộp, chuẩn hóa theo hàng; tỷ lệ có thể khác Recall trung bình fold.
Bộ 20 đã được chọn từ nhãn toàn Train; chưa độc lập với bước chọn đặc trưng.
Các kế hoạch trọng số lớp, tối ưu RF và đánh giá Test chưa phải kết quả đã có.

Tạo lại nội dung và hình: chạy `report/build_week5_6_slides.py` bằng Python có
pandas, numpy, matplotlib. Script dùng ZIP mẫu tại Downloads và bảng có sẵn;
không huấn luyện mô hình, không đọc Test. `source_manifest.json` lưu hash nguồn.
