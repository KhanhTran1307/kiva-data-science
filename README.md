# Kiva Crowdfunding — Đồ án cuối kỳ CSC17104

Đồ án môn Lập trình cho Khoa học Dữ liệu (CSC17104), Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM. Nhóm phân tích dữ liệu cho vay vi mô của Kiva để tìm hiểu vốn vay được phân bổ thế nào giữa các vùng, ngành nghề và nhóm người vay.

## Thành viên

| Họ tên | MSSV | GitHub |
|---|---|---|
| Trần Nguyễn Quốc Khánh | [MSSV] | KhanhTran1307 |
| Cáp Hửu Duy | [MSSV] | Huu-Duy |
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
| 1 | Khánh | Trong cùng một quốc gia, vùng có MPI cao hơn có số tiền trung bình mỗi khoản vay thấp hơn không? | Non-ML |
| 2 | Khánh | Dự đoán số tiền trung bình mỗi khoản vay của một đối tác mới từ sector, loại chủ đề vay, quốc gia và cờ `forkiva` | ML |
| 3 | Duy | [Câu hỏi] | Non-ML |
| 4 | Duy | [Câu hỏi] | ML |
| 5 | Khôi | Vốn chưa huy động tập trung ở ngành nào: do quy mô vốn yêu cầu hay tỷ lệ thiếu? | Non-ML |
| 6 | Khôi | Với khoản vay tương đồng về số tiền, quốc gia và thời điểm đăng, ngành nào vẫn có tỷ lệ chưa đủ vốn sau 7 ngày cao hơn? | ML |

Hai vị trí của Khôi là đề xuất để nhóm chốt bộ 6. Câu ứng viên thứ ba đã chốt cá nhân: **khoản vay nông nghiệp có kỳ hạn dài hơn và tỷ lệ trả nợ không theo tháng cao hơn các ngành khác không, khi so trong cùng quốc gia và nhóm quy mô khoản vay?** Cả ba câu, lợi ích và hướng làm nằm trong mục 3.3 notebook 01 và [bản tóm tắt](docs/questions_khoi_summary.md). Theo rubric đã cung cấp: câu vốn thiếu dùng **D3/D4/D6**, câu kỳ hạn dùng **D4/D5**. Nếu chọn cả hai, phần non-ML của Khôi phủ 4 tiêu chí; nếu chỉ chọn một, cần tính độ phủ chung với các câu khác. Mã D mô tả kế hoạch, chưa phải phần phân tích đã thực hiện.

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
    ├── explore_A.ipynb, explore_duy.ipynb, explore_khoi.ipynb   # khám phá từng file, sẽ gộp vào 01
    └── 02_preprocessing.ipynb          # làm sạch, nối, kiểm tra và xuất CSV
```

## Cách chạy

1. Tạo môi trường:
   ```
   conda env create -f environment.yml
   conda activate kiva
   ```
2. Tải dữ liệu: vào trang Kaggle ở trên, tải file zip và giải nén 4 file CSV vào `data/raw/`.
3. Chạy các notebook trong `notebooks/` theo thứ tự số ở đầu tên file (01, 02, 03...).

### Pipeline tiền xử lý

Mở `notebooks/02_preprocessing.ipynb`, chọn kernel môi trường `kiva`, rồi **Restart Kernel → Run All**. Notebook tự đọc bốn CSV, gọi các hàm trong `src/`, kiểm tra bản số phép nối và xuất `data/processed/kiva_merged.csv`. Không cần chạy các notebook khám phá trước; dữ liệu sinh ra không commit vào Git.

Chạy kiểm tra code từ thư mục gốc:

```bash
python -m unittest discover -s tests -v
```

Khi đọc CSV kết quả, dùng `pd.read_csv(path, keep_default_na=False, na_values=[""])` để giữ mã quốc gia `NA` của Namibia; parse lại các cột ngày với UTC và khóa số nguyên nullable nếu cần.

**Trạng thái tích hợp trên `clean_loans`:** hàm bảng vùng được tích hợp từ nhánh Khánh; giữ chủ đề gốc và thêm cột nhóm riêng cho EDA. Các hàm `clean_theme_ids()`, `clean_mpi()` và `build_dataset()` là bản tích hợp theo kế hoạch nhóm do Duy chưa triển khai (Khôi xác nhận ngày 20/11); cần Duy đối chiếu trước khi nhóm merge. `build_dataset()` nhận keyword arguments `loans`, `theme_ids`, `themes_region`, `mpi` là các bảng đã sạch và trả một DataFrame.

MPI sau gộp là hồ sơ vùng của cặp đối tác–chủ đề, không phải MPI chính xác của người vay. Cờ `theme_partner_mismatch` chỉ các khoản có mã đối tác khác nhau giữa bảng khoản vay và bảng chủ đề; cần kiểm tra riêng khi phân tích vùng. Không dùng tự động các cột kết quả gọi vốn hoặc đặc trưng vùng tổng hợp làm đầu vào ML lúc đăng bài.

## Sử dụng LLM

Các lần sử dụng công cụ LLM được ghi trong `LLM_USAGE.md`.
