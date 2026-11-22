# Tuần 5 — kết quả Logistic Regression

- Bộ 23: Macro-F1 trung bình từ 0.3239 đến 0.3874; tuần 4 = 0.3239, tuần 24 = 0.3874.

- Bộ 20: Macro-F1 trung bình từ 0.3209 đến 0.3851; tuần 4 = 0.3209, tuần 24 = 0.3851.

**Câu hỏi 1.** Chênh lệch nhỏ nhất giữa Logistic Regression và từng đối chứng trên mọi mốc/bộ là +0.0703 Macro-F1; cả hai bộ đều vượt cả hai DummyClassifier tại cả năm mốc.

**Câu hỏi 2.** Chênh lệch ghép cặp Δ = Macro-F1(20) − Macro-F1(23):

- Tuần 4: Δ trung bình -0.0031, ĐLC 0.0027; khoảng giữa fold [-0.0075; -0.0004], 0/5 fold dương, 5/5 fold âm; Δ Recall Fail -0.0057, Withdrawn +0.0002.

- Tuần 8: Δ trung bình -0.0010, ĐLC 0.0021; khoảng giữa fold [-0.0040; +0.0014], 2/5 fold dương, 3/5 fold âm; Δ Recall Fail +0.0020, Withdrawn +0.0012.

- Tuần 12: Δ trung bình -0.0016, ĐLC 0.0025; khoảng giữa fold [-0.0041; +0.0011], 2/5 fold dương, 3/5 fold âm; Δ Recall Fail -0.0097, Withdrawn +0.0011.

- Tuần 16: Δ trung bình -0.0025, ĐLC 0.0012; khoảng giữa fold [-0.0037; -0.0006], 0/5 fold dương, 5/5 fold âm; Δ Recall Fail -0.0089, Withdrawn +0.0015.

- Tuần 24: Δ trung bình -0.0023, ĐLC 0.0019; khoảng giữa fold [-0.0045; -0.0004], 0/5 fold dương, 5/5 fold âm; Δ Recall Fail -0.0040, Withdrawn +0.0000.

Mốc có |Δ trung bình| lớn nhất là tuần 4 (-0.0031). Đây là mô tả số liệu, chưa phải kết luận ý nghĩa thống kê.

Bộ 20 có Macro-F1 trung bình thấp hơn tại 5/5 mốc; 3/5 mốc có cả năm chênh lệch fold âm. Giảm ba đầu vào tương ứng 13.04% số đặc trưng gốc. Kết quả cho phép cân nhắc bộ 20 như phương án đơn giản hơn, kèm chênh lệch hiệu năng đã định lượng ở trên; mức suy giảm có chấp nhận được hay không còn phụ thuộc yêu cầu ứng dụng. Chưa có ngưỡng tương đương được xác định trước hoặc kiểm định tương đương; không khẳng định bộ 20 tốt hơn hay tương đương thống kê.

Tuần 8, bộ 23: Recall Fail 0.4779 ± 0.0129; Withdrawn 0.0493 ± 0.0068.

Tuần 8, bộ 20: Recall Fail 0.4799 ± 0.0146; Withdrawn 0.0505 ± 0.0055.

Vượt đối chứng trên Macro-F1 chưa đủ để kết luận phát hiện tốt sinh viên nguy cơ. Recall Withdrawn và Distinction ở tuần 8 đều thấp trong bảng kết quả; mô hình còn bỏ sót phần lớn hai lớp này. Cần cải thiện khả năng phát hiện trước khi cân nhắc ứng dụng cảnh báo sớm; thực nghiệm hiện tại chỉ là mô hình cơ sở.

**Giới hạn.** Bộ 20 đã được chọn với thông tin nhãn trên Train tuần 4, gồm cả các validation fold hiện tại. CV này là kiểm chứng bước đầu của hai danh sách cố định, không độc lập hoàn toàn với lựa chọn đặc trưng. Các fold có phần fit chồng lấp; ĐLC không phải sai số chuẩn hay khoảng tin cậy. Từng tuần có quần thể còn đủ điều kiện khác nhau, nên xu hướng theo tuần không chỉ phản ánh thời gian quan sát dài hơn. Không có kiểm định ý nghĩa thống kê, đánh giá công bằng theo nhóm hoặc đánh giá Test.

**Hướng tiếp theo.** So sánh Random Forest ở tuần sau theo cùng phương án chia; nghiên cứu quy trình chọn đặc trưng nằm hoàn toàn trong fold và đánh giá theo nhóm. Test tiếp tục được giữ cho lần đánh giá cuối cùng sau khi chốt quy trình.