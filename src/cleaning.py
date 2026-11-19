"""Các hàm làm sạch dùng chung cho dự án Kiva.

Quy ước: mỗi hàm nhận DataFrame thô (đọc thẳng từ data/raw/), trả về một
DataFrame mới đã làm sạch và in số dòng/cột trước và sau.
"""

# Ký tự xuất hiện khi chữ có dấu bị hỏng encoding trong file gốc,
# ví dụ "Fundación" -> "FundaciÍ_n", "São Paulo" -> "SÍo Paulo".
ENCODING_ERROR_CHAR = "Í"

# Sửa tay các giá trị khóa mpi_region bị lỗi encoding. Lỗi làm mất thông tin
# (cùng "Í_" có thể là ó, í, ư...) nên không giải mã ngược tự động được.
# File MPI cũng hỏng theo kiểu khác ("Sðo Paulo"), vì vậy clean_mpi() nên gọi
# fix_mpi_region_names() cho cột LocationName để hai bên khớp nhau.
MPI_REGION_FIXES = {
    "SÍ\x8do Paulo, Brazil": "São Paulo, Brazil",  # \x8d: ký tự điều khiển ẩn trong file gốc
    "Sðo Paulo, Brazil": "São Paulo, Brazil",
}


def _report(name, before, after):
    print(f"[{name}] dòng: {before.shape[0]:,} -> {after.shape[0]:,} | "
          f"cột: {before.shape[1]} -> {after.shape[1]}")


def fix_mpi_region_names(s):
    """Thay các tên vùng MPI bị lỗi encoding bằng tên đúng."""
    return s.replace(MPI_REGION_FIXES)


def clean_themes_region(df, rare_min_count=10):
    """Làm sạch loan_themes_by_region.csv.

    Các bước (lý do xem mục 1.3, 3.2, 4.2 và 7.3 trong explore_A.ipynb):
    1. Bỏ các cột thừa hoặc trùng thông tin.
    2. Chuyển forkiva từ Yes/No sang bool.
    3. Sửa khóa mpi_region bị lỗi encoding; đánh dấu tên partner/vùng bị lỗi.
    4. Đánh dấu dòng có mpi_region chỉ là mã ISO quốc gia (không có MPI cấp vùng).
    5. Thêm amount_per_loan = amount / number.
    6. Gộp các Loan Theme Type có ít hơn rare_min_count dòng thành "Other".

    Không bước nào bỏ dòng, nên số dòng giữ nguyên.
    """
    out = df.copy()

    # 1. Bỏ cột: geocode_old thiếu 92,4%; geocode/geo/names/mpi_geo trùng với
    #    lat, lon, region; LocationName = region + ", " + country.
    drop_cols = ["geocode_old", "geocode", "names", "geo", "mpi_geo", "LocationName"]
    out = out.drop(columns=drop_cols)

    # 2. forkiva
    out["forkiva"] = out["forkiva"].map({"Yes": True, "No": False})

    # 3. Lỗi encoding
    out["mpi_region"] = fix_mpi_region_names(out["mpi_region"])
    out["name_encoding_error"] = (
        out["Field Partner Name"].str.contains(ENCODING_ERROR_CHAR, na=False)
        | out["region"].str.contains(ENCODING_ERROR_CHAR, na=False)
    )

    # 4. mpi_region chỉ là mã ISO-3 (ví dụ "PHL") -> không nối được MPI cấp vùng
    out["mpi_is_iso_only"] = out["mpi_region"].str.fullmatch(r"[A-Z]{3}", na=False)

    # 5. Số tiền mỗi khoản vay (number > 0 ở mọi dòng, đã kiểm tra ở mục 2.6)
    out["amount_per_loan"] = out["amount"] / out["number"]

    # 6. Gộp Loan Theme Type hiếm
    counts = out["Loan Theme Type"].value_counts()
    rare = counts[counts < rare_min_count].index
    out["Loan Theme Type"] = out["Loan Theme Type"].where(
        ~out["Loan Theme Type"].isin(rare), "Other"
    )

    _report("clean_themes_region", df, out)
    print(f"  gộp {len(rare)} Loan Theme Type hiếm (< {rare_min_count} dòng) thành 'Other'")
    print(f"  mpi_region chỉ là mã ISO: {out['mpi_is_iso_only'].sum():,} dòng")
    print(f"  tên partner/vùng lỗi encoding: {out['name_encoding_error'].sum():,} dòng")
    return out
