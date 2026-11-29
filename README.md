# Kiva Crowdfunding — Đồ án cuối kỳ CSC17104

Đồ án môn Lập trình cho Khoa học Dữ liệu (CSC17104), Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM. Nhóm phân tích dữ liệu cho vay vi mô của Kiva để tìm hiểu vốn vay được phân bổ thế nào giữa các vùng, ngành nghề và nhóm người vay.

- **GitHub Repository:** https://github.com/KhanhTran1307/kiva-data-science

## Thành viên

| Họ tên | MSSV | GitHub |
|---|---|---|
| Trần Nguyễn Quốc Khánh | 24120192 | KhanhTran1307 |
| Cáp Hửu Duy | 24120177 | Huu-Duy |
| Nguyễn Đức Anh Khôi | 24120076 | Domi1712 |

## Phân công

| Thành viên | Khám phá dữ liệu | Tiền xử lý | Câu hỏi |
|---|---|---|---|
| Khánh | Mục 3.1; `loan_themes_by_region.csv` | `clean_themes_region()`; gộp notebook 01; README | Câu 1, 2 |
| Duy | `kiva_mpi_region_locations.csv`, `loan_theme_ids.csv`; khảo sát notebook Kaggle | `clean_theme_ids()`, `clean_mpi()`, nối các bảng (`src/merge.py`) | Câu 3, 4 |
| Khôi | `kiva_loans.csv` | `clean_loans()`, notebook tiền xử lý | Câu 5, 6 |

## Dataset

- **Tên:** Data Science for Good: Kiva Crowdfunding
- **Nguồn:** Kaggle, https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding
- **Đơn vị công bố:** Kiva (tài khoản Kaggle chính thức `kiva`), phiên bản 5 ngày 02/03/2018.
- **License:** CC0: Public Domain.
- **Cách thu thập:** hồ sơ hành chính từ nền tảng cho vay của Kiva. Đối tác tài chính địa phương duyệt khoản vay và đăng thông tin người vay lên Kiva, sau đó người cho vay góp vốn trực tuyến. Dữ liệu gồm các khoản vay đăng từ 01/01/2014 đến 26/07/2017.

Dataset gồm 4 bảng:

| File | Số dòng × cột | Một dòng là |
|---|---|---|
| `kiva_loans.csv` | 671.205 × 20 | Một khoản vay |
| `loan_theme_ids.csv` | 779.092 × 4 | Chủ đề vay của một khoản vay |
| `loan_themes_by_region.csv` | 15.736 × 21 | Một chủ đề vay của một đối tác tại một vùng |
| `kiva_mpi_region_locations.csv` | 2.772 × 9 | Chỉ số nghèo đa chiều (MPI) của một vùng |

Chi tiết về nguồn, license, cách thu thập và các thiên lệch đã biết nằm ở mục 3.1 trong `notebooks/01_collection_exploration.ipynb`.

## Các notebook công khai liên quan

| Notebook | Tác giả | Nội dung |
|---|---|---|
| [Simple Exploration Notebook - Kiva](https://www.kaggle.com/code/sudalairajkumar/simple-exploration-notebook-kiva) | Sudalai Rajkumar | Phân tích đơn biến và hai biến trên `kiva_loans.csv` |
| [A Very Extensive Kiva Exploratory Analysis](https://www.kaggle.com/code/codename007/a-very-extensive-kiva-exploratory-analysis) | Ashok Lathwal | Hành vi vay vốn, giới tính người vay, MPI giữa các quốc gia |
| [Understand poverty to optimize microloans](https://www.kaggle.com/code/gpreda/understand-poverty-to-optimize-microloans) | Gabriel Preda | Bản đồ nhiệt và phân cụm phân bố nghèo đói |
| [Kiva Data Exploration](https://www.kaggle.com/code/gpreda/kiva-data-exploration) | Gabriel Preda | Trực quan hóa các chỉ số hoạt động của Kiva |

**Điểm khác của nhóm:** các notebook trên chủ yếu mô tả dữ liệu hoặc so sánh MPI *giữa* các quốc gia. Nhóm nối cả bốn bảng ở cấp khoản vay, so sánh các vùng *trong cùng* một quốc gia, kiểm soát các biến gây nhiễu như sector, quốc gia và đối tác, và chia dữ liệu ML theo đối tác (câu 2) hoặc theo thời gian (câu 6) để tránh rò rỉ thông tin.

## Câu hỏi nghiên cứu

| # | Người sở hữu | Câu hỏi | Loại | Tiêu chí | Notebook |
|---|---|---|---|---|---|
| 1 | Khánh | Trong cùng một quốc gia, vùng có MPI cao hơn có nhận được nhiều khoản vay hơn không? Quan hệ đó còn giữ khi tách theo sector và đổi ngưỡng số vùng không? | Non-ML | D1, D4, D5, D6 | [03_question_1](notebooks/03_question_1.ipynb) |
| 2 | Khánh | Dự đoán số tiền vay của một khoản vay thuộc đối tác mới từ thông tin lúc nộp hồ sơ; thêm MPI của vùng (và cờ MPI ≥ 0,2) có làm sai số giảm không? | ML | — | [04_question_2](notebooks/04_question_2.ipynb) |
| 3 | Duy | Vùng nghèo có ít người vay nữ hơn không, và chênh lệch còn giữ khi so trong cùng quốc gia, cùng đối tác không? | Non-ML | D1, D3, D4, D5 | [05_question_3](notebooks/05_question_3.ipynb) |
| 4 | Duy | Ở vùng nghèo, tỷ trọng gói tín dụng chuyên biệt (Agriculture, Water and Sanitation, Rural Inclusion) có cao hơn không, và trong cùng một đối tác tỷ trọng này có tăng khi sang vùng nghèo không? | Non-ML | D1, D3, D4, D5 | [06_question_4](notebooks/06_question_4.ipynb) |
| 5 | Khôi | Tỷ trọng số khoản vay và vốn yêu cầu theo ngành thay đổi qua các quý do chuyển dịch trong từng quốc gia hay do cơ cấu quốc gia? | Non-ML | D2, D3, D4, D6 | [07_question_5](notebooks/07_question_5.ipynb) |
| 6 | Khôi | Với khoản vay tương đồng về số tiền, quốc gia và thời điểm đăng, ngành nào vẫn có tỷ lệ chưa đủ vốn sau 7 ngày cao hơn? | ML | — | [08_question_6](notebooks/08_question_6.ipynb) |

Vùng nghèo là vùng có MPI ≥ 0,2 (lý do chọn ngưỡng ở mục "Quy ước" của `04_question_2.ipynb`). Mô tả đầy đủ (động lực, tiêu chí D, thiết kế câu ML) nằm ở mục 3.3 trong `notebooks/01_collection_exploration.ipynb`.

## Kết quả chính

1. **Không.** Trong cùng một quốc gia, vùng nghèo hơn không nhận nhiều khoản vay hơn: ρ Spearman trung bình −0,056, CI 95% [−0,203; 0,084] trên 25 quốc gia.
2. Mô hình dự đoán số tiền vay cho đối tác mới tốt hơn baseline (MAE log 0,522 so với 0,749), nhưng **thêm MPI không giúp**, vì 72,9% phương sai của MPI nằm giữa các quốc gia và `country` đã chứa thông tin đó.
3. Vùng nghèo có tỷ lệ người vay nữ thấp hơn 20,92 điểm (62,53% so với 83,45%), nhưng **phần lớn chênh lệch đến từ đối tác**: trong cùng đối tác, CI của chênh lệch chứa 0.
4. Tỷ trọng gói tín dụng chuyên biệt ở vùng nghèo cao hơn 9,57 điểm, nhưng trong cùng đối tác chỉ còn +1,52 điểm, CI [−0,40; +4,62] chứa 0.
5. Cơ cấu ngành có chuyển dịch (Personal Use tăng, Retail và Housing giảm), nhưng một phần do cơ cấu quốc gia: trên 52 quốc gia, mức tăng tỷ trọng số khoản Personal Use giảm từ 4,74 xuống 2,46 điểm sau chuẩn hóa.
6. Sau điều chỉnh theo số tiền, quốc gia và thời điểm, Retail có xác suất chưa đủ vốn sau 7 ngày cao nhất trong ba ngành so sánh được. CatBoost có Brier 0,2007 trên test 2017, tốt hơn baseline 0,2448.

Phát hiện chung, hạn chế và hướng phát triển nằm trong `notebooks/09_conclusion.ipynb`.

## Cấu trúc thư mục

```
kiva-data-science/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── slides.pdf               # slide thuyết trình
├── data/
│   ├── raw/                 # 4 file CSV gốc (không commit)
│   └── processed/           # dữ liệu đã làm sạch (không commit)
├── src/
│   ├── cleaning.py          # các hàm làm sạch dùng chung
│   ├── merge.py             # build_dataset(): nhận bốn DataFrame đã sạch
│   └── stats_utils.py       # bootstrap theo cụm đối tác (câu 3, 4)
└── notebooks/
    ├── 01_collection_exploration.ipynb   # 3.1 thu thập, 3.2 khám phá, 3.3 câu hỏi
    ├── 02_preprocessing.ipynb            # làm sạch, nối, kiểm tra, xuất CSV
    ├── 03_question_1.ipynb               # 3.4 phân tích câu hỏi 1
    ├── 04_question_2.ipynb               # 3.4 phân tích câu hỏi 2
    ├── 05_question_3.ipynb               # 3.4 phân tích câu hỏi 3
    ├── 06_question_4.ipynb               # 3.4 phân tích câu hỏi 4
    ├── 07_question_5.ipynb               # 3.4 phân tích câu hỏi 5
    ├── 08_question_6.ipynb               # 3.4 phân tích câu hỏi 6
    └── 09_conclusion.ipynb               # 3.5 tổng kết, hạn chế, hướng phát triển, reflection
```

Mục 3.2 (khám phá dữ liệu) trong `01_collection_exploration.ipynb` được gộp từ ba notebook khám phá riêng của Khánh, Duy và Khôi. Ba notebook riêng này không nằm trong bài nộp; toàn bộ nội dung cần đọc đã có ở mục 3.2.

## Cách chạy

1. Tạo môi trường:
   ```
   conda env create -f environment.yml
   conda activate kiva
   ```
2. Tải dữ liệu: vào trang Kaggle ở trên, tải file zip và giải nén 4 file CSV vào `data/raw/`.
3. Chạy các notebook theo thứ tự, mỗi notebook bằng **Restart Kernel → Run All** với kernel môi trường `kiva`:
   1. `01_collection_exploration.ipynb`
   2. `02_preprocessing.ipynb`: tạo `data/processed/kiva_merged.csv` mà câu 2 và câu 3 cần.
   3. `03_question_1.ipynb` đến `08_question_6.ipynb`. Câu 1 và câu 4 đọc `data/raw/` và gọi hàm trong `src/`; câu 5 và câu 6 đọc trực tiếp `data/raw/kiva_loans.csv`; câu 6 cần CatBoost (đã có trong `environment.yml`).
   4. `09_conclusion.ipynb`

Câu 6 chưa xác minh được snapshot date, nên mô hình chính chỉ dùng các khoản có thời điểm đủ vốn hợp lệ; kết luận không tự động áp dụng cho toàn bộ khoản vay. Notebook giải thích giới hạn này ngay từ phần mở đầu.

### Pipeline tiền xử lý

`02_preprocessing.ipynb` đọc bốn CSV, gọi các hàm sạch chung, kiểm tra phép nối và xuất `data/processed/kiva_merged.csv`, `regional_loans_mpi.csv` cùng báo cáo `merge_coverage.csv`. Không cần chạy notebook khám phá trước; dữ liệu sinh ra không commit vào Git. Cũng có thể chạy `python -m src.merge` từ thư mục gốc để tạo hai bảng dữ liệu qua cùng các hàm sạch, nối và xuất.

Khi đọc CSV kết quả, dùng `pd.read_csv(path, keep_default_na=False, na_values=[""])` để giữ mã quốc gia `NA` của Namibia; parse lại các cột ngày với UTC và khóa số nguyên nullable nếu cần.

Các hàm sạch nằm ở `src/cleaning.py`, nhận DataFrame và trả bản sao; chỉ wrapper CLI/notebook đọc file. Bảng vùng giữ nguyên nhãn chủ đề, không tạo nhóm hiếm. `clean_mpi(df, require_coords=False)` giữ cả vùng thiếu tọa độ, chỉ lọc tọa độ khi làm GIS.

Giao diện nối/xuất:

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `build_dataset(*, loans, theme_ids, themes_region, mpi)` | Bốn bảng đã sạch | DataFrame khoản vay, không đọc/ghi file |
| `build_regional_dataset(*, themes_region, mpi)` | Bảng vùng và MPI đã sạch | Các dòng đối tác–chủ đề–vùng có MPI |
| `write_datasets(loans, regional, processed_dir)` | Hai bảng kết quả | Hai CSV chuẩn, kiểm tra id/mã quốc gia khi đọc lại |
| `merge_kiva_pipeline(raw_dir, processed_dir)` | Đường dẫn đầu vào/đầu ra | Chạy đủ bốn hàm sạch, nối, xuất và trả `(loans, regional)` |

Khoản vay được nối bằng **`partner_id` từ bảng khoản vay + `Loan Theme ID` + `region`**, có kiểm tra thêm quốc gia ở các dòng khớp. `MPI` là giá trị tra theo địa bàn khớp, không phải MPI trung bình của cặp đối tác–chủ đề.

Các cờ cần phân biệt: `theme_id_matched` (khớp id), `region_triplet_matched` (khớp bộ ba), `mpi_matched` (có MPI); `theme_partner_mismatch` (54 khoản khác mã) và `theme_partner_missing_mismatch` (6 khoản chỉ một bảng có mã). Trên dữ liệu hiện tại: giữ 671.205 khoản vay × 47 cột, 533.462 khoản khớp bộ ba, 459.053 khoản có MPI (68,39%), bảng vùng có 9.671 dòng × 24 cột. Khớp tên vùng không phải xác minh độc lập nơi cư trú người vay. Không dùng tự động các cột kết quả gọi vốn hay tổng tiền vùng làm feature ML lúc đăng bài.

## Sử dụng LLM

Các lần sử dụng công cụ LLM được ghi trong `LLM_USAGE.md`.
