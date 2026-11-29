# Kiva Crowdfunding — Đồ án cuối kỳ CSC17104

Đồ án môn Lập trình cho Khoa học Dữ liệu (CSC17104), Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM. Nhóm phân tích dữ liệu cho vay vi mô của Kiva để tìm hiểu vốn vay được phân bổ thế nào giữa các vùng, ngành nghề và nhóm người vay.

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

**Điểm khác của nhóm:** các notebook trên chủ yếu mô tả dữ liệu hoặc so sánh MPI giữa các quốc gia. Nhóm so sánh trong cùng một quốc gia và kiểm soát các biến gây nhiễu như sector, quốc gia. Câu hỏi ML chia dữ liệu theo thời gian hoặc theo đối tác để tránh rò rỉ thông tin. [Bổ sung điểm khác của từng câu hỏi khi chốt xong 6 câu.]

## Câu hỏi nghiên cứu

| # | Người sở hữu | Câu hỏi | Loại |
|---|---|---|---|
| 1 | Khánh | Trong cùng một quốc gia, vùng có MPI cao hơn có nhận được nhiều khoản vay hơn không? Quan hệ đó còn giữ khi tách theo sector và đổi ngưỡng số vùng không? | Non-ML |
| 2 | Khánh | Dự đoán số tiền vay của một khoản vay thuộc đối tác mới từ thông tin lúc nộp hồ sơ; thêm MPI của vùng (và cờ MPI ≥ 0,2) có làm sai số giảm không? | ML |
| 3 | Duy | [Câu hỏi] | Non-ML |
| 4 | Duy | [Câu hỏi] | ML |
| 5 | Khôi | Tỷ trọng số khoản vay và vốn yêu cầu theo ngành thay đổi qua các quý do chuyển dịch trong từng quốc gia hay do cơ cấu quốc gia? | Non-ML |
| 6 | Khôi | Với khoản vay tương đồng về số tiền, quốc gia và thời điểm đăng, ngành nào vẫn có tỷ lệ chưa đủ vốn sau 7 ngày cao hơn? | ML |

Khôi đề xuất hai câu hiện tại: câu cơ cấu ngành theo thời gian (non-ML, thiết kế D2–D6) và câu huy động đủ vốn sau 7 ngày (ML). Nội dung hiện hành nằm ở mục 3.3 trong [notebook 01](notebooks/01_collection_exploration.ipynb); hai câu non-ML cũ đã được thay thế. Các tài liệu câu hỏi trong `docs/` lưu đề xuất trước lần cập nhật này. Mã D mô tả kế hoạch, chưa phải kết quả phân tích đã thực hiện.

Mô tả đầy đủ (động lực, tiêu chí D, thiết kế câu ML) nằm ở mục 3.3 trong `notebooks/01_collection_exploration.ipynb`.

## Kết quả chính

[Điền sau khi phân tích xong: 3–5 phát hiện quan trọng nhất.]

## Cấu trúc thư mục

```
kiva-data-science/
├── README.md
├── environment.yml
├── LLM_USAGE.md
├── data/
│   ├── raw/                 # 4 file CSV gốc (không commit)
│   └── processed/           # dữ liệu đã làm sạch (không commit)
├── src/
│   ├── cleaning.py          # các hàm làm sạch dùng chung
│   └── merge.py             # build_dataset(): nhận bốn DataFrame đã sạch
└── notebooks/
    ├── 01_collection_exploration.ipynb   # 3.1 thu thập, 3.2 khám phá, 3.3 câu hỏi
    ├── explore_khanh.ipynb, explore_duy.ipynb, explore_khoi.ipynb   # bản khám phá riêng của từng người, đã gộp vào mục 3.2 của 01 (giữ để tham khảo)
    ├── 02_preprocessing.ipynb          # làm sạch, nối, kiểm tra và xuất CSV
    └── conclusion.ipynb                # 3.5 tổng kết: phát hiện chính, hạn chế, hướng phát triển, reflection từng người
```

## Cách chạy

1. Tạo môi trường:
   ```
   conda env create -f environment.yml
   conda activate kiva
   ```
2. Tải dữ liệu: vào trang Kaggle ở trên, tải file zip và giải nén 4 file CSV vào `data/raw/`.
3. Chạy các notebook trong `notebooks/` theo thứ tự số ở đầu tên file (01, 02, 03...).

### Hai câu hỏi của Khôi

- [Sector Trends — cơ cấu ngành theo thời gian](notebooks/khoi-q1-sector-trends.ipynb).
- [Slow Funding — so sánh ngành sau điều chỉnh](notebooks/khoi-q2-slow-funding.ipynb): notebook ML nối tiếp câu cơ cấu ngành, gồm kiểm tra nhãn ngày 7, CV theo thời gian có gap, Dummy/Logistic/CatBoost, đánh giá test 2017 và chuẩn hóa trên tập tham chiếu có chồng lấp. Có bootstrap theo đối tác và kiểm tra độ nhạy với nhãn thiếu, mô hình, phạm vi tham chiếu và mốc 3/7/14 ngày.

Notebook câu 2 đọc trực tiếp `data/raw/kiva_loans.csv` và gọi `clean_loans`; chạy độc lập bằng **Restart Kernel → Run All** trong môi trường có CatBoost (đã bổ sung vào `environment.yml`). Do chưa xác minh snapshot date, mô hình chính chỉ dùng các khoản có thời điểm đủ vốn hợp lệ; kết luận không tự động áp dụng cho toàn bộ khoản vay. Notebook giữ kết quả thực thi và giải thích giới hạn này ngay từ phần mở đầu.

### Pipeline tiền xử lý

Mở `notebooks/02_preprocessing.ipynb`, chọn kernel môi trường `kiva`, rồi **Restart Kernel → Run All**. Notebook đọc bốn CSV, gọi các hàm sạch chung, kiểm tra phép nối và xuất `data/processed/kiva_merged.csv`, `regional_loans_mpi.csv` cùng báo cáo `merge_coverage.csv`. Không cần chạy notebook khám phá trước; dữ liệu sinh ra không commit vào Git.

Cũng có thể chạy `python -m src.merge` từ thư mục gốc để tạo hai bảng dữ liệu qua cùng các hàm sạch/nối/xuất. Tên file khoản vay chuẩn là `kiva_merged.csv`; không dùng đồng thời tên `kiva_loans_merged.csv` của PR Duy.

Chạy kiểm tra code từ thư mục gốc:

```bash
python -m unittest discover -s tests -v
```

Khi đọc CSV kết quả, dùng `pd.read_csv(path, keep_default_na=False, na_values=[""])` để giữ mã quốc gia `NA` của Namibia; parse lại các cột ngày với UTC và khóa số nguyên nullable nếu cần.

**Trạng thái trên `integrate_preprocessing`:** đã tích hợp main sau PR Khánh (3381522) và nhánh Duy (ca7642a). Bảng vùng giữ nguyên nhãn chủ đề theo bản sửa Khánh, không tạo nhóm hiếm. Các hàm sạch nằm ở `src/cleaning.py`, nhận DataFrame và trả bản sao; chỉ wrapper CLI/notebook đọc file. `clean_mpi(df, require_coords=False)` giữ cả vùng thiếu tọa độ, chỉ lọc tọa độ khi làm GIS.

Giao diện nối/xuất:

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `build_dataset(*, loans, theme_ids, themes_region, mpi)` | Bốn bảng đã sạch | DataFrame khoản vay, không đọc/ghi file |
| `build_regional_dataset(*, themes_region, mpi)` | Bảng vùng và MPI đã sạch | Các dòng đối tác–chủ đề–vùng có MPI |
| `write_datasets(loans, regional, processed_dir)` | Hai bảng kết quả | Hai CSV chuẩn, kiểm tra id/mã quốc gia khi đọc lại |
| `merge_kiva_pipeline(raw_dir, processed_dir)` | Đường dẫn đầu vào/đầu ra | Chạy đủ bốn hàm sạch, nối, xuất và trả `(loans, regional)` |

Luồng mới nối khoản vay bằng **`partner_id` từ bảng khoản vay + `Loan Theme ID` + `region`**, theo code Duy; kiểm tra thêm quốc gia ở các dòng khớp. `MPI` là giá trị tra theo địa bàn khớp, không phải MPI trung bình của cặp đối tác–chủ đề. Bỏ các cột hồ sơ tổng hợp cũ (`mpi_mean`, `mpi_median`, `region_profile_matched`, các tổng theo cặp), không dùng chúng để điền thiếu cho cột `MPI` mới.

Các cờ cần phân biệt: `theme_id_matched` (khớp id), `region_triplet_matched` (khớp bộ ba), `mpi_matched` (có MPI); `theme_partner_mismatch` (54 khoản khác mã) và `theme_partner_missing_mismatch` (6 khoản chỉ một bảng có mã). Trên dữ liệu hiện tại: giữ 671.205 khoản vay × 47 cột, 533.462 khoản khớp bộ ba, 459.053 khoản có MPI (68,39%), bảng vùng có 9.671 dòng × 24 cột. Khớp tên vùng không phải xác minh độc lập nơi cư trú người vay. Không dùng tự động các cột kết quả gọi vốn hay tổng tiền vùng làm feature ML lúc đăng bài.

Nhánh tích hợp còn cần thành viên review trước merge main. Code của Duy đã nằm trong lịch sử nhánh này; không cần merge PR Duy riêng trước PR tích hợp.

## Sử dụng LLM

Các lần sử dụng công cụ LLM được ghi trong `LLM_USAGE.md`.
