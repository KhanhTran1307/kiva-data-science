# Kế hoạch triển khai `clean_loans()`

**Người phụ trách:** Nguyễn Đức Anh Khôi · **Ngày:** 18/11/2026 · **Branch:** `clean_loans`

Kế hoạch lập ngày 18/11; đã triển khai `src/cleaning.py::clean_loans` ngày 20/11/2026. Hàm vượt qua 5 kiểm tra tự động bằng `python -m unittest discover -s tests -v` và kiểm tra trực tiếp trên 671.205 khoản vay. Các mục dưới ghi lại hợp đồng và quyết định triển khai để notebook `02_preprocessing.ipynb` sử dụng trước bước gộp dữ liệu.

## 1. Yêu cầu và hợp đồng hàm

```python
def clean_loans(df: pd.DataFrame) -> pd.DataFrame:
    ...
```

- Nhận DataFrame thô, làm việc trên bản sao và trả DataFrame đã làm sạch; không thay đổi đầu vào.
- Không đọc/ghi file, không nối bảng và không huấn luyện mô hình trong hàm.
- Giữ nguyên số dòng, thứ tự, index và các cột gốc; thêm đặc trưng và cờ kiểm tra. Không tự loại dòng thiếu dữ liệu hoặc bất thường.
- In số dòng trước/sau, số mã quốc gia được bổ sung, số lỗi parse ngày và các bất thường chính.
- Kiểm tra đủ cột cần dùng: `id`, `partner_id`, `country`, `country_code`, `borrower_genders`, `loan_amount`, `funded_amount`, `posted_time`, `disbursed_time`, `funded_time`, `date`. Thiếu cột thì báo lỗi rõ tên.
- `id` phải không thiếu và duy nhất; khóa có giá trị không nguyên phải báo lỗi thay vì làm tròn. Đề xuất `id` và `partner_id` dùng `Int64` của pandas, giữ tên cột hiện tại; cần thống nhất với Duy trước tích hợp.

## 2. Kết quả kiểm tra dữ liệu thực

Kiểm tra trực tiếp `data/raw/kiva_loans.csv` ngày 18/11/2026:

| Nội dung | Kết quả |
|---|---:|
| Kích thước | 671.205 dòng × 20 cột |
| `id` thiếu / trùng | 0 / 0 |
| `partner_id` thiếu | 13.507 |
| Khóa `id`, `partner_id` có phần thập phân khác 0 | 0 |
| Namibia thiếu `country_code` | 8; không có quốc gia khác thiếu mã |
| `borrower_genders` thiếu | 4.221 |
| Nhãn giới tính sau tách, strip và lower | Chỉ có `female`, `male` |
| Lỗi parse mới ở 4 cột ngày | 0 |
| `disbursed_time` thiếu | 2.396 |
| `funded_time` thiếu | 48.331 |
| `days_to_fund` âm | 1: `id=1281091`, khoảng −17,5053 ngày |
| Giải ngân trước đăng bài | 624.422 |
| `loan_amount` thiếu hoặc ≤ 0 | 0 |
| `funded_amount` thiếu hoặc âm | 0 |
| `funded_amount > loan_amount` | 2 |
| Đã đủ vốn nhưng thiếu `funded_time` | 3 |

Đọc lại với `keep_default_na=False` xác nhận 8 mã Namibia là chuỗi rỗng trong CSV hiện tại, không phải chuỗi `NA` bị pandas chuyển thành missing. Sau khi điền mã `NA`, bước xuất/đọc lại CSV vẫn cần quy ước giữ mã này như chuỗi hợp lệ.

## 3. Quy tắc xử lý dự kiến

### Mã quốc gia và khóa

- Chỉ điền `country_code = "NA"` khi `country` là Namibia và mã đang thiếu/rỗng; không điền `NA` cho các quốc gia khác.
- Nếu Namibia đã có mã khác không rỗng, báo bất thường thay vì tự ghi đè.
- Ép khóa sang kiểu số nguyên nullable sau kiểm tra tính hợp lệ; giữ missing `partner_id`, không thay bằng một đối tác giả.

### Các cột ngày

- Chuyển `posted_time`, `disbursed_time`, `funded_time`, `date` bằng `pd.to_datetime(..., utc=True, errors="coerce")`.
- Với mỗi cột, phân biệt giá trị thiếu sẵn với giá trị có nội dung nhưng parse thất bại; in số lượng riêng.
- Không điền thời gian giả và không coi giải ngân trước đăng bài là lỗi cần sửa.

### Tách giới tính người vay

- Tách `borrower_genders` bằng dấu phẩy, strip và lower từng token; giữ cột gốc.
- Thêm `n_female`, `n_male`, `n_borrowers` kiểu `Int64`; với chuỗi hợp lệ, `n_borrowers = n_female + n_male`.
- Chuỗi thiếu/rỗng: cả ba giá trị là `pd.NA`, không phải 0.
- Token lạ hoặc token rỗng trong một danh sách không rỗng: đánh dấu `invalid_borrower_genders`, để cả ba số đếm là thiếu nhằm tránh đếm thiếu người. Missing thông thường không tính là token lỗi.
- Không `explode` thành nhiều dòng vì mỗi dòng đầu ra vẫn phải là một khoản vay.

### Tỷ lệ tài trợ

- `funding_ratio = funded_amount / loan_amount` khi cả hai là số hữu hạn, `loan_amount > 0` và `funded_amount >= 0`.
- Nếu không thỏa điều kiện, để tỷ lệ thiếu và đánh dấu `invalid_funding_amounts`; giữ số tiền gốc.
- **Không clip tỷ lệ về 1.** Giữ tỷ lệ lớn hơn 1 và thêm `is_overfunded` cho các dòng hợp lệ có tài trợ vượt yêu cầu. Đây là thay đổi có chủ ý so với notebook khám phá, nơi tỷ lệ đã bị clip.
- `funding_ratio` là thông tin kết quả gọi vốn, không được dùng làm đầu vào dự đoán lúc đăng bài.

### Thời gian huy động đủ vốn

- Tính `(funded_time - posted_time).dt.total_seconds() / 86400`, giữ phần lẻ của ngày; không dùng `.dt.days` vì sẽ làm tròn xuống quanh mốc 7 ngày.
- Thiếu một trong hai mốc thì `days_to_fund` thiếu, không thay bằng 0.
- Với chênh lệch âm: đặt `invalid_funding_time = True`, chuyển riêng `days_to_fund` thành thiếu; giữ nguyên hai mốc thời gian đã parse và giữ dòng. Không lấy trị tuyệt đối, đổi thành 0 hay đoán ngày đúng.
- Các trường hợp không âm có cờ `False`; cờ này chỉ chỉ ra thứ tự thời gian âm, không khẳng định dòng có đủ dữ liệu. Missing thời gian vẫn thể hiện bằng `NaT`/giá trị dẫn xuất thiếu.
- Chưa tạo nhãn ngày 7 hoặc `is_fully_funded` trong hàm này. Nhãn ngày 7 thuộc bước phân tích sau khi xác minh điều kiện quan sát; 3 khoản đã đủ vốn nhưng thiếu thời gian không thể suy ra ngày đủ vốn.

## 4. Thứ tự triển khai

1. Kiểm tra schema/khóa, tạo bản sao và thống nhất kiểu khóa với phần merge.
2. Bổ sung mã Namibia, chuyển kiểu ngày và ghi nhận lỗi parse.
3. Tách giới tính, tạo ba cột số đếm và cờ token lỗi.
4. Tính tỷ lệ tài trợ, thời gian huy động và các cờ bất thường.
5. Kiểm tra số dòng/index/`id` được bảo toàn; in tóm tắt rồi trả DataFrame.
6. Kiểm tra độc lập hàm trước khi gọi từ notebook; cập nhật notebook để dùng hàm thay vì sao chép logic.

Các tên cờ nêu trên là schema đề xuất để dùng thống nhất khi triển khai. Mọi cột dẫn xuất được tính lại từ cột nguồn nếu đã tồn tại, giúp gọi lại hàm không nhân đôi cột hay tích lũy biến đổi.

## 5. Kiểm tra cần thực hiện khi implement

- **Dữ liệu thật:** giữ 671.205 dòng, `id` duy nhất, 8 mã Namibia được bổ sung khi đọc CSV mặc định; 1 thời lượng âm được đánh dấu và để thiếu; 2 khoản vượt vốn giữ tỷ lệ > 1; 4.221 dòng thiếu giới tính không thành 0 người.
- **Trường hợp biên:** chuỗi giới tính có khoảng trắng/chữ hoa, missing/rỗng/token lạ; số tiền bằng 0, âm, thiếu hoặc không hữu hạn; ngày thiếu/không parse được; thời gian âm và đúng 7 ngày.
- **Hợp đồng:** đầu vào không đổi; index không liên tục vẫn căn đúng dòng; gọi hai lần cho cùng kết quả; thiếu cột, trùng `id` hoặc khóa không nguyên báo lỗi rõ.
- **Tích hợp:** kiểm tra kiểu khóa với các bảng của Duy; kiểm tra mã `NA` còn nguyên khi notebook ghi và đọc lại CSV theo quy ước missing đã thống nhất.

Tiêu chí hoàn thành: hàm chạy độc lập, các kiểm tra trên đạt, notebook có thể gọi hàm và mọi quyết định xử lý đều truy vết được. Việc nối bảng, xuất file và giải các câu hỏi không thuộc trách nhiệm riêng của `clean_loans()`.
