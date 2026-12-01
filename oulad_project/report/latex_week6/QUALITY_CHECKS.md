# Kiểm tra bản báo cáo tuần 6 gửi giảng viên

## Biên tập nội dung

- PDF 9 trang; bỏ phụ lục A và các chi tiết về mã nguồn, tệp dữ liệu hoặc bàn giao.
- Giải thích bốn nhãn kết quả, đơn vị lượt học, kiểm định chéo và Precision/Recall/F1.
- Phân tích ngắn gọn, chỉ rõ đánh đổi giữa Macro-F1 và phát hiện lớp nguy cơ.
- Chỉ giữ tài liệu tham khảo [1] về OULAD; không có trích dẫn còn treo.
- Giữ form A4, article 11pt, T5/babel-vietnamese và macro bảng/hình tuần 5.

## Số liệu và phạm vi

- Đối chiếu 100 bản ghi kiểm định RF/LR, sáu bảng dữ liệu và 38 giá trị trong văn bản.
- Chênh lệch ghép cặp và ĐLC mẫu được tính trước khi làm tròn; phân biệt trung bình kiểm định với số liệu gộp.
- Bốn ảnh giữ nguyên byte; 11 bảng/hình đều được dẫn chiếu trong nội dung.
- 269 tệp cũ và 32 đầu vào thực nghiệm giữ nguyên mã băm. Không huấn luyện lại hoặc mở Test.
- Nêu rõ giới hạn lựa chọn đặc trưng, thay đổi thành phần mẫu và chưa kiểm định ý nghĩa thống kê.

## Biên dịch và bố cục

- Đã biên dịch ba lượt bằng pdfLaTeX / pdfTeX 1.40.29 và duyệt render toàn bộ 9 trang.
- Không có lỗi tràn hộp, thiếu ký tự, tham chiếu chưa xác định hoặc nội dung vượt biên trang.
- Tài liệu tham khảo được đặt sau kết luận, tránh dành riêng một trang cho một mục.
- Có cảnh báo microtype không chặn biên dịch về căn nhô font đơn cách của liên kết DOI; không phát hiện lỗi hiển thị tiếng Việt.
- PDF/ZIP được kiểm tra hash; thử biên dịch từ ZIP giải nén được ghi tại `output/package_smoke_test.json`.

Kết quả máy đọc: `output/validation.json`, `output/package_validation.json`.
Ảnh từng trang: `output/preview_academic/`.
