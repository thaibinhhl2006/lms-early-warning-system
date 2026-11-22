# So sánh hai bộ đặc trưng cho Logistic Regression

**Kết quả chính.** Δ Macro-F1 trung bình từ -0.0031 đến -0.0010; bộ 23 cao hơn trung bình ở 5/5 mốc. Các tuần 4, 16, 24 có cả 5 fold nghiêng về bộ 23. Tuần 8 và 12 có chênh lệch đổi dấu giữa fold. Độ chênh nhỏ không chứng minh tương đương; việc một thanh ĐLC cắt 0 cũng không phải kiểm định ý nghĩa thống kê.

**Ảnh hưởng theo lớp.** Δ Recall Fail nằm trong [-0.97; +0.20] điểm phần trăm; giảm nhiều nhất ở tuần 12. Δ Recall Withdrawn nằm trong [+0.00; +0.15] điểm phần trăm. Đây là chênh lệch giữa hai bộ, không phải Recall tuyệt đối: tăng nhẹ ở Withdrawn chưa khắc phục mức Recall thấp đã thấy tại tuần 8.

**Mức thay đổi dự đoán.** Hai bộ đưa ra cùng nhãn cho 94.05%–97.98% lượt học tùy tuần. Các thanh thể hiện những lượt chuyển từ đúng thành sai và ngược lại khi bỏ ba đặc trưng. Chênh lệch hai số đếm là thay đổi số dự đoán đúng gộp OOF, không phải thay đổi Macro-F1. Không cộng số lượt qua các tuần để diễn giải thành số sinh viên độc lập.

**Mốc đáng chú ý.** Tuần 4 có |Δ Macro-F1 trung bình| lớn nhất (-0.0031); tuần 8 có |Δ trung bình| nhỏ nhất (-0.0010). Việc đánh giá tập trung vào tuần 8 đã được xác định trước giai đoạn chạy thử, không phải chọn mốc sau khi thấy kết quả thuận lợi.

**Đánh đổi độ gọn và hiệu năng.** Giảm 23 xuống 20 là giảm 13.04% số đặc trưng gốc. Trong các fold đã chạy, số cột sau biến đổi của bộ 23 là 52–52, của bộ 20 là 49–49. Bộ 20 không vượt bộ 23 về Macro-F1 trung bình ở mốc nào; dữ liệu hiện tại hỗ trợ diễn giải đây là phương án đầu vào gọn hơn đi kèm mức giảm hiệu năng đã đo được. Nếu mục tiêu là Macro-F1 cao nhất trong thí nghiệm này thì bộ 23 là lựa chọn tốt hơn. Chưa có ngưỡng suy giảm chấp nhận được được xác định trước, nên chưa thể khẳng định bộ 20 tương đương hay việc giảm chiều là miễn phí về hiệu năng.

**Khả năng cảnh báo.** Tuần 8, Recall Withdrawn của bộ 23/20 lần lượt là 4.93%/5.05%; Recall Fail là 47.79%/47.99%. Khoảng cách nhỏ giữa hai bộ không làm mất đi hạn chế chung: mô hình còn bỏ sót phần lớn Withdrawn và khoảng một nửa Fail tại mốc này.

**Giải thích ba biến bị bỏ.** Hai biến click trùng thông tin gốc ở cùng mốc, nhưng sau log1p có thể tạo biểu diễn khác nhau cho mô hình tuyến tính. Cột thiếu IMD trùng cột One-Hot Unknown; giữ bản sao vẫn có thể làm thay đổi tác động hiệu dụng của phạt L2. Thông tin đơn biến thấp của gender không loại trừ mọi tác động khi kết hợp các biến. Thí nghiệm bỏ đồng thời ba biến không xác định được đóng góp riêng của từng biến; cũng chưa đánh giá công bằng theo nhóm.

**Giới hạn kết luận.** Đây là so sánh ghép cặp mô tả trên năm fold cố định của Train. Bộ 20 đã được chọn bằng thông tin trên toàn Train ở tuần 4, nên CV chưa độc lập hoàn toàn với chọn đặc trưng. Các phần fit chồng lấp; ĐLC không phải khoảng tin cậy. Chưa kiểm định ý nghĩa hoặc tương đương thống kê, chưa đánh giá Test, chưa chứng minh kết quả áp dụng cho thuật toán khác. Quần thể đủ điều kiện thay đổi theo tuần, nên chỉ ghép cặp hai bộ trong cùng tuần.