# Đề xuất 3 câu hỏi nghiên cứu

**Người phụ trách:** Nguyễn Đức Anh Khôi · **MSSV:** 24120076 · **Dữ liệu:** `kiva_loans.csv`

## Câu 1 — Dự đoán khả năng chưa đủ vốn sau 7 ngày (ML)

**Câu hỏi:** Khi so sánh các khoản vay tương đồng về số tiền, quốc gia và thời điểm đăng, ngành nào vẫn có tỷ lệ chưa huy động đủ vốn sau 7 ngày cao hơn? Khoảng cách giữa các ngành khác bao nhiêu so với khi so sánh trực tiếp?

**Lợi ích:** Giúp nhân viên Kiva phụ trách hỗ trợ huy động vốn nhận diện ngành có nguy cơ huy động vốn chậm ngay từ thông tin lúc đăng bài, đồng thời giúp so sánh các ngành có cơ cấu khoản vay khác nhau công bằng hơn.

**Hướng thực hiện:** Xác định nhãn ngày 7 từ thời gian đăng và thời gian đủ vốn; tách các khoản chưa xác định được trạng thái. So sánh logistic regression và một mô hình boosting với baseline, chia tập và cross-validation theo thời gian, chỉ dùng đầu vào có lúc đăng bài và tiền xử lý trong scikit-learn Pipeline. Chọn tham số trên train, đánh giá test một lần bằng PR-AUC và Brier score; phân tích lỗi theo nhóm và dùng permutation importance để diễn giải. Dùng logistic regression tính xác suất trên cùng tập hồ sơ tham chiếu có dữ liệu tương đồng; vẽ tỷ lệ quan sát và xác suất sau điều chỉnh cho từng ngành. Cần xác minh mốc chốt dữ liệu trước khi gán nhãn cho các khoản chưa đủ vốn; kết quả không diễn giải như tác động nhân quả.

## Câu 2 — Vốn chưa huy động tập trung ở đâu? (Non-ML)

**Câu hỏi:** Tại thời điểm ghi nhận dữ liệu, phần vốn chưa huy động trên Kiva tập trung ở những ngành nào? Mức tập trung đó đến từ quy mô vốn yêu cầu lớn hay tỷ lệ vốn còn thiếu cao, và kết luận có giữ khi so sánh theo quốc gia và thời điểm đăng không?

**Lợi ích:** Phân biệt ngành thiếu nhiều vốn vì nhu cầu huy động lớn với ngành có tỷ lệ huy động thấp, làm cơ sở xác định nhóm cần tìm hiểu thêm về khó khăn gọi vốn.

**Hướng thực hiện:** Tính tổng vốn yêu cầu, tổng vốn thiếu và tỷ lệ thiếu theo ngành. Phân rã theo công thức **vốn thiếu = vốn yêu cầu × tỷ lệ thiếu**, so với mức tham chiếu dùng tỷ lệ thiếu chung. Kiểm tra lại theo quốc gia và tháng/quý đăng bài; trình bày bằng biểu đồ tỷ trọng vốn thiếu và bảng so sánh. Kết quả phản ánh thời điểm ghi nhận, không phải vốn thiếu cuối cùng hay số tiền người vay chưa nhận.

**Tiêu chí:** D3 (vốn thiếu/tỷ lệ thiếu), D4 (quốc gia và thời điểm đăng), D6 (so kết quả có/không loại 1% khoản vay lớn nhất).

## Câu 3 — Kỳ hạn và lịch trả nợ của khoản vay nông nghiệp (Non-ML)

**Câu hỏi:** Các khoản vay nông nghiệp có kỳ hạn dài hơn và tỷ lệ trả nợ không theo tháng cao hơn các ngành khác không? Chênh lệch còn giữ khi so sánh trong cùng quốc gia và các nhóm quy mô khoản vay tương đồng không?

**Lợi ích:** Làm rõ đặc điểm kỳ hạn và lịch trả nợ của khoản vay nông nghiệp, đồng thời phân biệt khác biệt theo ngành với khác biệt do quốc gia và quy mô khoản vay.

**Hướng thực hiện:** So sánh phân phối `term_in_months` và cơ cấu từng loại `repayment_interval` giữa Agriculture với các ngành có đủ dữ liệu. Phân tầng theo quốc gia và nhóm tiền vay, chuẩn hóa về cùng cơ cấu rồi so chênh lệch trước/sau. Trình bày bằng biểu đồ phân phối kỳ hạn và cơ cấu lịch trả nợ; không suy luận về khả năng trả nợ hoặc sự phù hợp mùa vụ khi chưa có dữ liệu tương ứng.

**Tiêu chí:** D4 (quốc gia và quy mô vay), D5 (khoảng tin cậy bootstrap 95% theo cụm đối tác cho chênh lệch kỳ hạn và tỷ lệ lịch trả nợ).
