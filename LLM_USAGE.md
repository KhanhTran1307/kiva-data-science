# Nhật ký sử dụng LLM

| Ngày | Thành viên | Công cụ | Đã hỏi gì | Đã dùng / sửa câu trả lời thế nào |
|---|---|---|---|---|
| 30/10/2026 | Trần Nguyễn Quốc Khánh | Claude | Gợi ý nguồn thông tin về dataset (metadata trên Kaggle, các bài blog của Kiva) và tính vài số liệu mô tả sơ bộ từ các file CSV | Tôi tự mở từng nguồn để kiểm tra license, đơn vị công bố, ngày công bố và quy trình cho vay, và tự chạy lại code pandas để kiểm tra số dòng, khoảng thời gian và số quốc gia trước khi dùng trong mục 3.1 |
| 06/11/2026 | Trần Nguyễn Quốc Khánh | Claude | Kiểm tra phần markdown mục 1 (ý nghĩa một dòng, data dictionary, các quyết định) trong `explore_A.ipynb` so với dữ liệu | Claude chỉ ra các bước kiểm tra còn thiếu và các câu chưa chính xác (LocationName, encoding trong `mpi_region`, thiếu ISO); tôi thêm code kiểm tra,  Claude sửa cách diễn đạt và tôi chạy lại notebook để xác nhận output |
| 07/11/2026 | Trần Nguyễn Quốc Khánh | Claude | Vì sao kernel chết khi vẽ biểu đồ matplotlib | Claude xác định nguyên nhân là threading layer Intel OpenMP của MKL trong env `kiva`; đặt `MKL_THREADING_LAYER=SEQUENTIAL` thì vẽ được |
| 07/11/2026 | Trần Nguyễn Quốc Khánh | Claude | Hướng dẫn cách xác định join key giữa file A và các file khác (`loan_theme_ids.csv`, `kiva_loans.csv`, `kiva_mpi_region_locations.csv`) | Claude chỉ ra key cho từng phép nối và các điểm cần kiểm tra (`Partner ID` bị đọc thành float, lỗi encoding làm nối hụt, một theme trải nhiều vùng làm nhân bản dòng); tôi dùng làm cơ sở cho mục 6 trong `explore_A.ipynb` |
