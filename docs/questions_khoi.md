# Câu hỏi nghiên cứu — Nguyễn Đức Anh Khôi

**MSSV:** 24120076

Giai đoạn 2: 14–20/11/2026. Cả 3 câu dưới đây đã được Khôi chốt ngày 18/11/2026 để nhóm xét vào bộ 6 câu. Đây chưa phải xác nhận duyệt của nhóm hoặc giảng viên; phần trả lời sẽ thực hiện sau khi được duyệt.

Đã đối chiếu rubric do Khôi cung cấp ngày 20/11: câu 2 dùng D3, D4, D6; câu 3 dùng D4, D5. Đây là thiết kế dự kiến, chưa phải kết quả phân tích đã hoàn thành. Khi nhóm chốt, đưa câu hỏi chính thức vào sau tóm tắt 3.2 của `01_collection_exploration.ipynb` và liệt kê ngắn trong README.

## Câu 1 — ML — Bản chốt

**Khi so sánh các khoản vay tương đồng về số tiền, quốc gia và thời điểm đăng, ngành nào vẫn có tỷ lệ chưa huy động đủ vốn sau 7 ngày cao hơn? Khoảng cách giữa các ngành khác bao nhiêu so với khi so sánh trực tiếp?**

### Động lực

Tỷ lệ chưa đủ vốn của một ngành có thể liên quan đến cơ cấu khoản vay của ngành đó: số tiền lớn hơn, hoạt động ở các quốc gia khác hoặc được đăng trong các giai đoạn khác. Câu hỏi kết hợp đánh giá mô hình dự đoán trạng thái ngày 7 với so sánh ngành trên cùng tập hồ sơ tham chiếu. **Người dùng dự kiến:** nhân viên Kiva phụ trách hỗ trợ huy động vốn, dùng dự đoán ngay khi đăng bài để nhận diện nhóm khoản vay cần theo dõi hoặc hỗ trợ truyền thông; không dùng kết quả để kết luận người vay có trả được nợ hay không.

### Dữ liệu

- Bảng: `kiva_loans.csv`.
- Đầu vào mô hình: `sector`, `loan_amount`, `country`, các đặc trưng lịch suy ra từ `posted_time` và có sẵn khi đăng bài.
- Chỉ dùng để xác định nhãn/kiểm tra: `funded_time`, `funded_amount`; dùng `id` để theo dõi khoản vay.
- Người sở hữu: Nguyễn Đức Anh Khôi.

### Hướng làm sơ bộ

1. **Xác định nhãn:** `1 = chưa huy động đủ vốn sau 7 ngày`, `0 = đã đủ vốn trong vòng 7 ngày`, tính từ `posted_time`. Với `funded_time` hợp lệ, so sánh trực tiếp với mốc 7 ngày; đúng mốc được tính là đã đủ. Kiểm tra các dòng thời gian âm hoặc trạng thái mâu thuẫn trước khi gán nhãn.
2. **Xử lý trạng thái chưa xác định:** khoản đã đủ vốn nhưng thiếu `funded_time` không xác định được thời điểm đủ vốn. Khoản còn thiếu vốn khi ghi nhận chỉ được gán nhãn 1 nếu xác minh đã được quan sát đủ 7 ngày. Cần xác minh mốc chốt dữ liệu từ nguồn; không tự coi ngày đăng cuối cùng là ngày chốt. Nếu không xác minh được, giữ trạng thái chưa xác định, báo cáo tỷ lệ và cơ cấu các dòng bị loại; kết luận chỉ áp dụng cho tập xác định được nhãn. Đây là điều kiện cần giải quyết trước khi chạy mô hình.
3. **Thiết kế đánh giá theo thời gian:** chia train/test bằng `posted_time`, giữ giai đoạn cuối làm test; chọn mô hình bằng cross-validation theo thời gian trên train. Bảo đảm nhãn của các mẫu huấn luyện đã có thể được biết ở thời điểm dự đoán tập tiếp theo, bằng khoảng cách tối thiểu 7 ngày giữa hai tập. Đặt mọi bước tiền xử lý có học từ dữ liệu (điền khuyết, mã hóa, chuẩn hóa, gộp nhãn hiếm nếu dùng) trong scikit-learn `Pipeline`, fit riêng trên train của từng fold. Chọn tham số chỉ bằng CV trên train; đóng băng thiết kế rồi đánh giá test một lần, không chỉnh mô hình theo kết quả test.
4. **So sánh mô hình:** baseline dự đoán xác suất bằng tỷ lệ nhãn 1 trên train, logistic regression và một mô hình cây boosting. Đánh giá khả năng phân biệt bằng PR-AUC, đồng thời đánh giá chất lượng xác suất bằng Brier score và biểu đồ calibration. PR-AUC tập trung vào lớp chưa đủ vốn khi lớp này ít gặp; báo cáo kèm tỷ lệ lớp và baseline. Brier score/calibration kiểm tra chất lượng xác suất vì câu hỏi dùng xác suất trung bình. Accuracy đơn lẻ có thể cao chỉ nhờ dự đoán lớp đa số.
5. **Tránh rò rỉ kết quả:** không đưa `funded_amount`, `funded_time`, `funding_ratio`, `days_to_fund`, `lender_count` vào đầu vào. Không dùng `tags` nếu chưa xác minh được thông tin đó có sẵn lúc đăng bài. Bộ đầu vào ban đầu không cần tags.
6. **So sánh ngành sau điều chỉnh:** dùng logistic regression để ước tính xác suất cho từng ngành trên cùng tập hồ sơ tham chiếu thuộc tập đánh giá. Giới hạn vào các quốc gia, khoảng tiền vay và giai đoạn có đủ dữ liệu giữa các ngành được so sánh; không ép mô hình dự đoán cho các kết hợp không được dữ liệu hỗ trợ. Tính tỷ lệ quan sát trên cùng phạm vi mẫu. Báo cáo chênh lệch cặp ngành trước/sau điều chỉnh và mức thay đổi bằng điểm phần trăm; kèm khoảng bất định nếu khả thi.

7. **Phân tích lỗi và diễn giải:** báo cáo lỗi/calibration theo ngành, quốc gia, nhóm số tiền và giai đoạn đăng, kèm số mẫu và một số dòng dự đoán sai rõ rệt. Tính permutation importance sau khi chốt mô hình để mô tả biến mô hình dựa vào; kết hợp so sánh xác suất đã chuẩn hóa để trả lời câu hỏi gốc, không đồng nhất importance với tác động nhân quả. Không dùng phân tích test này để chọn lại mô hình.

### Sản phẩm dự kiến và giới hạn

- Bảng so sánh baseline và hai mô hình trên test.
- Biểu đồ hai điểm cho mỗi ngành: tỷ lệ quan sát và xác suất sau điều chỉnh; kèm số mẫu và bảng chênh lệch giữa các ngành.
- Đây là so sánh liên hệ sau điều chỉnh, không kết luận ngành gây ra việc khó huy động vốn. Việc loại các dòng không xác định nhãn có thể làm thay đổi cơ cấu mẫu và phải được mô tả.

## Câu 2 — Non-ML — Bản chốt

**Tại thời điểm ghi nhận dữ liệu, phần vốn chưa huy động trên Kiva tập trung ở những ngành nào? Mức tập trung đó đến từ quy mô vốn yêu cầu lớn hay tỷ lệ vốn còn thiếu cao, và kết luận có giữ khi so sánh theo quốc gia và thời điểm đăng không?**

### Động lực

Một ngành có tổng vốn thiếu lớn chưa chắc có tỷ lệ huy động thấp: ngành đó có thể đơn giản chiếm phần lớn vốn yêu cầu. Câu hỏi tách hai thành phần này và bổ sung góc nhìn số tiền cho góc nhìn số khoản vay của câu 1.

### Dữ liệu

- Bảng: `kiva_loans.csv`.
- Cột: `id`, `sector`, `loan_amount`, `funded_amount`, `country`, `posted_time`.
- Người sở hữu: Nguyễn Đức Anh Khôi.

### Hướng làm sơ bộ

1. Kiểm tra tiền vay bằng 0/âm, giá trị thiếu và trường hợp vốn tài trợ lớn hơn vốn yêu cầu; ghi rõ cách xử lý trước khi tổng hợp. Với bản ghi hợp lệ, tính `shortfall = max(loan_amount - funded_amount, 0)`.
2. Với mỗi ngành, tính tổng vốn yêu cầu, tổng vốn thiếu, tỷ trọng trong tổng vốn thiếu và **tỷ lệ vốn thiếu = tổng vốn thiếu / tổng vốn yêu cầu**. Không thay tỷ lệ này bằng trung bình tỷ lệ thiếu của từng khoản vay.
3. Phân rã theo đẳng thức: **vốn thiếu của ngành = vốn yêu cầu của ngành × tỷ lệ vốn thiếu của ngành**. Tạo mốc so sánh bằng vốn yêu cầu của ngành nhân với tỷ lệ thiếu chung; phần chênh so với vốn thiếu thực tế cho thấy ngành có tỷ lệ thiếu cao/thấp hơn mức chung. Đây là phân rã mô tả, không phải tác động nhân quả.
4. Lặp lại phân tích trong các nhóm quốc gia và cohort đăng bài (tháng hoặc quý, tùy số mẫu). Kiểm tra ngành nào vẫn có tỷ lệ thiếu cao trong các nhóm tương đồng; có thể chuẩn hóa theo cùng trọng số quốc gia–cohort trên phạm vi có đủ dữ liệu.
5. **D6 — độ bền kết luận:** so sánh kết quả giữ toàn bộ khoản vay hợp lệ với kết quả bỏ 1% khoản có `loan_amount` lớn nhất (ngưỡng p99, báo số dòng/vốn bị loại). Báo rõ ngành nào đổi vị trí hoặc đổi mức chênh lệch; đây là kiểm tra độ nhạy, không mặc định khoản lớn là lỗi. Có thể kiểm tra thêm cửa sổ quan sát khi xác minh được mốc chốt, không tự đặt tuổi khoản vay.

### Sản phẩm dự kiến và giới hạn

- Biểu đồ tỷ trọng vốn thiếu theo ngành.
- Biểu đồ quy mô vốn yêu cầu và tỷ lệ vốn thiếu, kèm bảng vốn thiếu thực tế so với mốc tỷ lệ thiếu chung.
- Bảng/biểu đồ kiểm tra kết luận theo quốc gia và cohort.
- Kết quả mô tả trạng thái ghi nhận, không phải mức thiếu cuối cùng của vòng gọi vốn. Thiếu vốn huy động trên Kiva không đồng nghĩa người vay chưa nhận đủ tiền giải ngân.

**Tiêu chí câu 2:** D3 — tạo vốn thiếu và tỷ lệ thiếu; D4 — kiểm soát quốc gia và thời điểm đăng; D6 — đối chiếu kết luận khi thay ngưỡng giữ khoản vay lớn. Chia nhóm theo tháng/quý tự nó chưa đủ để nhận D2.

## Câu 3 — Non-ML — Bản chốt

**Các khoản vay nông nghiệp có kỳ hạn dài hơn và tỷ lệ trả nợ không theo tháng cao hơn các ngành khác không? Chênh lệch còn giữ khi so sánh trong cùng quốc gia và các nhóm quy mô khoản vay tương đồng không?**

### Động lực

Chuyển sang cấu trúc khoản vay thay vì tiếp tục phân tích kết quả huy động vốn. Khảo sát liệu kỳ hạn và lịch trả nợ có khác nhau theo ngành, đồng thời kiểm tra vai trò của quốc gia và số tiền vay.

### Dữ liệu và hướng làm sơ bộ

- Bảng: `kiva_loans.csv`; cột `sector`, `term_in_months`, `repayment_interval`, `loan_amount`, `country`, `posted_time`; thêm `partner_id` và `id` để bootstrap theo cụm đối tác.
- Người sở hữu: Nguyễn Đức Anh Khôi.
- Kiểm tra giá trị kỳ hạn bất thường và ý nghĩa từng nhãn `repayment_interval`. Giữ riêng các nhãn, gồm `bullet`, `irregular` và `weekly` nếu có; không coi tất cả các lịch không theo tháng là cùng một cơ chế trả nợ.
- So sánh phân phối kỳ hạn (trung vị, khoảng tứ phân vị) và cơ cấu lịch trả nợ của Agriculture với từng ngành đối chiếu có đủ dữ liệu, thay vì chỉ gộp mọi ngành còn lại.
- Phân tầng theo quốc gia và nhóm tiền vay trên phạm vi có dữ liệu tương đồng; so sánh chênh lệch trước/sau chuẩn hóa về cùng cơ cấu. Kiểm tra thêm theo giai đoạn đăng nếu cơ cấu thời gian khác biệt lớn.
- **D5 — độ bất định:** báo khoảng tin cậy bootstrap 95% cho chênh lệch kỳ hạn trung vị (tháng) và chênh lệch tỷ lệ lịch trả nợ không theo tháng (điểm phần trăm), trên phạm vi so sánh chung. Lấy mẫu lại theo cụm `partner_id` để giữ phụ thuộc trong cùng đối tác; dòng thiếu đối tác dùng `id` như cụm riêng và ghi rõ giả định. Tính lại thống kê/chuẩn hóa trong mỗi lần bootstrap; báo số cụm và hạn chế khi quá ít cụm.
- Đầu ra: biểu đồ phân phối kỳ hạn, cơ cấu lịch trả nợ và bảng chênh lệch sau điều chỉnh cơ cấu kèm khoảng tin cậy.
- **Tiêu chí câu 3:** D4 — so trong cùng quốc gia/nhóm tiền vay; D5 — khoảng tin cậy cho chênh lệch, không chỉ so hai trung bình.
- Không suy diễn lịch trả nợ phù hợp mùa vụ, khả năng trả nợ hay vỡ nợ: dữ liệu này không cung cấp dòng tiền và kết quả trả nợ thực tế để xác nhận các kết luận đó.

## Việc cần đối chiếu trước khi nhóm chốt bộ 6 câu

- Câu 2 có D3/D4/D6; câu 3 có D4/D5: nếu cả hai được chọn và thực hiện đầy đủ, cùng phủ D3/D4/D5/D6. Nếu chỉ chọn một câu non-ML của Khôi, phải tính lại độ phủ trên bộ câu hỏi thực sự được chọn. Câu non-ML của Khánh đang đề xuất D1/D3/D4; kết hợp câu 2 của Khôi có thể phủ D1/D3/D4/D6.
- Ba câu hiện đều dùng bảng khoản vay chính. Không tính là đáp ứng D1 ghép nhiều bảng; nhóm cần bảo đảm các câu khác khai thác dữ liệu nối nếu đó là yêu cầu của rubric.
- Câu 1 cần xác minh khả năng tạo nhãn ngày 7 và mức độ mất mẫu trước khi cam kết tính khả thi cuối cùng.

## Kế hoạch cá nhân đến hạn 20/11/2026

### Trạng thái thực hiện ngày 20/11

**Cập nhật sau khi nhóm fetch PR mới:** đã tạo `integrate_preprocessing` từ `clean_loans`, tích hợp main 3381522 (sửa Khánh) và code Duy ca7642a. Pipeline mặc định chuyển sang nối bộ ba đối tác–chủ đề–vùng của Duy; giữ các hàm sạch chung nhận DataFrame. Kết quả mới: 671.205 khoản vay × 47 cột; 533.462 khoản khớp bộ ba; 459.053 khoản có MPI, bảng vùng 9.671 dòng. Không còn dùng `mpi_mean`/`mpi_median` hay cột nhóm chủ đề cho EDA. Chi tiết giao diện và cách chạy ở README/notebook 02. Các số liệu 43 cột và độ phủ MPI hồ sơ phía dưới là lịch sử của bản trước, không dùng cho phiên bản mới. Cần review nhánh tích hợp trước merge main; không chỉnh nhật ký LLM trong lần tích hợp này.

- Đã triển khai `clean_loans()` và kiểm tra các trường hợp biên lẫn CSV thật.
- Đã tích hợp nhánh `clean_themes` của Khánh trên `clean_loans`, sửa bước gộp nhãn để giữ chủ đề gốc cho ML; chưa merge vào `main` hay thay nhánh của Khánh.
- Đã viết bản tích hợp `clean_theme_ids()`, `clean_mpi()`, `build_dataset()` theo kế hoạch nhóm do Duy chưa triển khai (Khôi xác nhận ngày 20/11). Cần Duy đối chiếu phiên bản này, không coi đây là code đã được Duy duyệt.
- Đã viết và chạy notebook `02_preprocessing.ipynb` từ kernel sạch, xuất `data/processed/kiva_merged.csv`: 671.205 dòng × 43 cột, kiểm tra đọc lại giữ mã `NA`. 629.021 khoản khớp hồ sơ vùng; 549.931 khoản có MPI hồ sơ; 54 khoản khác mã đối tác giữa hai bảng được đánh dấu.
- Đã đưa cả ba câu ứng viên vào mục 3.3 của notebook 01 và bổ sung README. Đề xuất hai vị trí trong bộ 6 là câu vốn thiếu (non-ML) và câu ngày 7 (ML); lựa chọn cuối thuộc nhóm.
- Đã review nhánh Khánh tại 231cf27 và ghi nhận vấn đề gộp nhãn; chưa đăng review GitHub từ phiên này. SSH lỗi xác thực, GitHub connector trả 404 khi đọc repo nên chưa push/mở PR hoặc gửi yêu cầu review.
- Đã nhận MSSV 24120076 và rubric D1–D6, đã bổ sung thiết kế theo tiêu chí. Còn cần nhóm chốt bộ câu hỏi, Duy đối chiếu bản tích hợp và ít nhất một thành viên review trước merge. Phần gộp khám phá 3.2/hoàn thiện thông tin toàn nhóm vẫn thuộc Khánh theo phân công.

Các checklist theo ngày bên dưới là kế hoạch ban đầu; trạng thái mới nhất là danh sách phía trên.

Lập ngày 18/11/2026, làm việc trên branch `clean_loans`. Các ô bên dưới là việc cần làm, không phải xác nhận đã hoàn thành. Chưa có giờ nộp chính thức; mục tiêu là sẵn sàng bàn giao trong buổi sáng 20/11, dành thời gian còn lại cho review và sửa lỗi trước giờ nhóm nộp.

### Ngày 18/11 — Chốt đầu vào và hoàn thành hàm làm sạch

**Ước lượng: 4–5 giờ, chia thành các phiên làm việc.**

- [ ] Gửi nhóm 3 câu đã chốt; lấy rubric D1–D6 để bổ sung tiêu chí, đề nghị xác nhận giờ nộp ngày 20/11. Nhờ Khánh cập nhật câu được chọn vào notebook chung và README.
- [ ] Thống nhất với Duy/Khánh giao diện các hàm: nhận DataFrame thô, trả DataFrame sạch, không sửa dữ liệu đầu vào, in số dòng trước/sau; thống nhất tên cột và kiểu `id`, `partner_id`/`Partner ID`, tên khóa chủ đề, thời gian UTC. Vì cùng sửa `src/cleaning.py`, mỗi người chỉ sửa hàm của mình và thống nhất thứ tự tích hợp.
- [ ] Rà dữ liệu để chốt quy tắc `clean_loans()`: xác nhận 8 dòng Namibia, các cột thời gian, chuỗi giới tính thiếu/bất thường, mẫu số tiền vay không hợp lệ, số dòng `days_to_fund` âm.
- [ ] Viết `clean_loans()` trong `src/cleaning.py`: phục hồi mã Namibia `NA` dựa trên `country`; ép kiểu ngày; tạo `n_female`, `n_male`, `n_borrowers`, `funding_ratio`, `days_to_fund`. Giữ giá trị thiếu giới tính là chưa biết, không tự coi là 0 người.
- [ ] Với `days_to_fund` âm: kiểm tra nguyên nhân, đánh dấu bất thường và để giá trị thời lượng dẫn xuất là thiếu nếu không sửa được từ bằng chứng; giữ các mốc thời gian gốc để truy vết, không tự đổi thành 0 hoặc lấy trị tuyệt đối. Phân biệt với `disbursed_time` trước `posted_time`, vốn có thể hợp lệ.
- [ ] Kiểm tra kết quả trên dữ liệu thật và một số trường hợp biên: không mất/nhân bản `id` ngoài quyết định được ghi rõ, không chia cho 0, không biến giá trị thiếu thành giới tính xác định, ngày lỗi được đếm và giải thích.
- [ ] Dành tối đa khoảng 45 phút khảo sát tính khả thi nhãn ngày 7 và nguồn mốc chốt dữ liệu. Nếu chưa xác minh được, ghi rõ điểm chưa giải quyết và báo nhóm; vẫn tiếp tục làm sạch/pipeline, không gán nhãn phỏng đoán.

**Đầu ra cuối ngày:** `clean_loans()` chạy được, bảng số lượng các trường hợp cần xử lý, quy ước tích hợp rõ ràng và 3 câu sẵn sàng cho nhóm xét chọn.

### Ngày 19/11 — Hoàn thiện notebook và tích hợp pipeline

**Ước lượng: 4–5 giờ.**

- [ ] Viết `notebooks/02_preprocessing.ipynb`: mô tả đầu vào/đầu ra, đọc 4 CSV, gọi các hàm trong `src/`, trình bày quyết định xử lý và thống kê trước/sau. Tránh chép lại logic làm sạch vào notebook.
- [ ] Tích hợp `clean_themes_region()` của Khánh, `clean_theme_ids()`, `clean_mpi()` và `build_dataset()` của Duy. Xác nhận `build_dataset()` nhận bảng thô hay bảng đã sạch để tránh làm sạch hai lần.
- [ ] Chạy pipeline đầy đủ ra `data/processed/kiva_merged.csv`. Kiểm tra số dòng, tính duy nhất của `id`, độ phủ khóa nối, tỷ lệ thiếu sau nối; các phép nối phải có kiểm tra bản số bằng `validate=` trong phần của Duy.
- [ ] Kiểm tra cách đọc/ghi giữ nguyên mã quốc gia `NA` của Namibia: đọc lại CSV xuất ra bằng quy ước xử lý missing đã thống nhất, tránh để pandas tự coi mã `NA` là giá trị thiếu.
- [ ] Restart kernel và Run All notebook; kiểm tra không phụ thuộc biến có sẵn hoặc đường dẫn riêng trên máy. Ghi rõ thư mục chạy và môi trường cần dùng.
- [ ] Mở PR phần của mình, yêu cầu ít nhất một thành viên review. Mô tả thay đổi, cách chạy, kiểm tra đã thực hiện và điểm còn phụ thuộc. Cập nhật `LLM_USAGE.md` theo công việc thực sự đã dùng LLM.
- [ ] Review ít nhất một PR của Duy hoặc Khánh, ưu tiên khóa nối, nguy cơ tăng số dòng và tương thích giao diện hàm với notebook của mình.

**Nếu hàm của nhóm chưa sẵn sàng:** hoàn thành phần đọc dữ liệu, làm sạch khoản vay, thống kê và bố cục notebook trước; chỉ rõ bước tích hợp còn thiếu trong PR. Không dùng hàm giả để báo pipeline thành công. Đề nghị nhóm bàn giao hàm trong ngày 19/11 để còn thời gian kiểm tra chung.

**Đầu ra cuối ngày:** PR có thể review; mục tiêu pipeline thực chạy và có CSV đầu ra đã kiểm tra. File dữ liệu sinh ra tuân theo quy ước repo, không mặc định đưa CSV lớn vào Git.

### Ngày 20/11 — Sửa review, xác nhận chạy được và bàn giao

**Ước lượng: 2–3 giờ và thời gian dự phòng trước giờ nộp.**

- [ ] Ưu tiên xử lý nhận xét PR, lỗi tích hợp và xung đột `src/cleaning.py`; tránh mở rộng đặc trưng ngoài yêu cầu giai đoạn này.
- [ ] Sau thay đổi cuối, chạy lại notebook từ kernel sạch trên phiên bản code đã tích hợp; xác nhận file xuất ra, số dòng và các kiểm tra dữ liệu vẫn đúng.
- [ ] Có ít nhất một người review trước khi merge theo quy ước nhóm; kiểm tra phiên bản cuối sau merge nếu có thay đổi khi tích hợp.
- [ ] Bàn giao cho Khánh: link PR, cách chạy notebook, đường dẫn đầu ra, số liệu kiểm tra chính, quyết định xử lý bất thường và giới hạn còn lại. Xác nhận các câu được nhóm chọn và tiêu chí D đã được đưa vào notebook chung/README.
- [ ] Đánh dấu công việc hoàn tất và ghi rõ phần còn chờ duyệt; giữ thời gian dự phòng cho lỗi chạy lại trước giờ nhóm gửi thầy.

**Điều kiện hoàn thành phần của Khôi:** `clean_loans()` đúng quy ước; `02_preprocessing.ipynb` chạy toàn bộ pipeline với hàm thật của nhóm; tạo được `kiva_merged.csv` và kiểm tra đầu ra; PR đã được review; câu hỏi và hướng làm đã bàn giao.

### Phạm vi ưu tiên trong ba ngày

1. Làm sạch khoản vay, tích hợp pipeline, kiểm tra đầu ra và hoàn tất review là phần triển khai bắt buộc.
2. Câu hỏi cần đủ rõ về dữ liệu, phương pháp và tính khả thi để xin duyệt. Việc xác minh nhãn ngày 7 có thể tiến hành song song, nhưng không cản triển khai pipeline chung.
3. Huấn luyện các mô hình, làm biểu đồ kết quả cuối và trả lời đầy đủ ba câu thuộc giai đoạn sau khi được duyệt; không xếp thành nghĩa vụ phải hoàn thành trước 20/11.
