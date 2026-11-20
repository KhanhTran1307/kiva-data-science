"""Làm sạch bảng khoản vay; mỗi hàm nhận/trả DataFrame, không đọc/ghi file."""

import numpy as np
import pandas as pd


LOAN_DATE_COLUMNS = ("posted_time", "disbursed_time", "funded_time", "date")


def clean_loans(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa kiva_loans, giữ dòng/index và không thay đổi đầu vào.

    Giữ missing, đánh dấu bất thường thay vì đoán giá trị đúng. Các biến
    funding_ratio/days_to_fund là kết quả huy động, không phải feature lúc đăng.
    Không gán nhãn ngày 7 vì cần xác minh thời gian quan sát ở bước phân tích.
    """
    required = {
        "id", "partner_id", "country", "country_code", "borrower_genders",
        "loan_amount", "funded_amount", *LOAN_DATE_COLUMNS,
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"clean_loans: thiếu cột {sorted(missing)}")
    if not df.columns.is_unique:
        raise ValueError("clean_loans: tên cột bị trùng")
    out = df.copy(deep=True)

    for column in ("id", "partner_id"):
        try:
            out[column] = pd.to_numeric(out[column], errors="raise").astype("Int64")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"clean_loans: {column} phải là số nguyên hoặc missing") from exc
    if out["id"].isna().any() or not out["id"].is_unique:
        raise ValueError("clean_loans: id phải duy nhất và không thiếu")

    codes = out["country_code"].astype("string")
    namibia = out["country"].astype("string").str.strip().eq("Namibia").fillna(False)
    code_missing = codes.isna() | codes.str.strip().eq("").fillna(False)
    conflict = namibia & ~code_missing & codes.ne("NA").fillna(False)
    if conflict.any():
        raise ValueError("clean_loans: Namibia có mã khác NA; cần kiểm tra dữ liệu gốc")
    repaired = namibia & code_missing
    out["country_code"] = codes.mask(repaired, "NA")

    date_report = {}
    for column in LOAN_DATE_COLUMNS:
        values = out[column]
        present = values.notna() & values.astype("string").str.strip().ne("").fillna(False)
        parsed = pd.to_datetime(values, utc=True, errors="coerce", format="mixed")
        date_report[column] = int((present & parsed.isna()).sum())
        out[column] = parsed

    genders = out["borrower_genders"].astype("string").str.strip().str.lower()
    gender_missing = genders.isna() | genders.eq("").fillna(False)
    valid = genders.str.fullmatch(r"(?:female|male)(?:\s*,\s*(?:female|male))*", na=False)
    out["invalid_borrower_genders"] = (~gender_missing & ~valid).astype(bool)
    out["n_female"] = genders.str.count(r"\bfemale\b").where(valid).astype("Int64")
    out["n_male"] = genders.str.count(r"\bmale\b").where(valid).astype("Int64")
    out["n_borrowers"] = out["n_female"] + out["n_male"]

    # Chỉ dùng các bản numeric tạm để giữ nguyên cột nguồn nếu đầu vào sai.
    loan = pd.to_numeric(out["loan_amount"], errors="coerce").astype("Float64")
    funded = pd.to_numeric(out["funded_amount"], errors="coerce").astype("Float64")
    valid_amounts = (np.isfinite(loan) & np.isfinite(funded) & loan.gt(0) & funded.ge(0)).fillna(False)
    out["invalid_funding_amounts"] = (~valid_amounts).astype(bool)
    out["funding_ratio"] = (funded.where(valid_amounts) / loan.where(valid_amounts)).astype("Float64")
    out["is_overfunded"] = (valid_amounts & funded.gt(loan)).fillna(False).astype(bool)

    elapsed = (out["funded_time"] - out["posted_time"]).dt.total_seconds() / 86400
    out["invalid_funding_time"] = elapsed.lt(0)
    out["days_to_fund"] = elapsed.mask(out["invalid_funding_time"]).astype("Float64")

    print(f"[clean_loans] dòng: {len(df):,} -> {len(out):,} | cột: {df.shape[1]} -> {out.shape[1]}")
    print(f"  bổ sung mã Namibia: {int(repaired.sum()):,}")
    for column, count in date_report.items():
        print(f"  {column}: thiếu sau parse {out[column].isna().sum():,}, lỗi parse mới {count:,}")
    for column in ("invalid_borrower_genders", "invalid_funding_amounts", "is_overfunded", "invalid_funding_time"):
        print(f"  {column}: {int(out[column].sum()):,}")
    return out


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
    6. Tạo Loan Theme Type Grouped cho EDA; giữ Loan Theme Type gốc cho ML.

    Cột Grouped học tần suất trên toàn bảng, không dùng làm feature ML.
    Với ML, học quy tắc gộp riêng trong pipeline trên train của từng fold.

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
    out["Loan Theme Type Grouped"] = out["Loan Theme Type"].where(
        ~out["Loan Theme Type"].isin(rare), "Other"
    )

    _report("clean_themes_region", df, out)
    print(f"  gộp {len(rare)} Loan Theme Type hiếm (< {rare_min_count} dòng) thành 'Other'")
    print(f"  mpi_region chỉ là mã ISO: {out['mpi_is_iso_only'].sum():,} dòng")
    print(f"  tên partner/vùng lỗi encoding: {out['name_encoding_error'].sum():,} dòng")
    return out


def clean_theme_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Tích hợp theo kế hoạch của Duy: chuẩn hóa khóa, giữ chủ đề thiếu.

    Bản trên branch clean_loans; cần đối chiếu với nhánh merge_data của Duy.
    """
    required = {"id", "Partner ID", "Loan Theme ID", "Loan Theme Type"}
    if not required.issubset(df.columns):
        raise ValueError(f"clean_theme_ids: thiếu cột {sorted(required - set(df.columns))}")
    out = df.copy()
    for col in ("id", "Partner ID"):
        out[col] = pd.to_numeric(out[col], errors="raise").astype("Int64")
    if out.id.isna().any() or not out.id.is_unique:
        raise ValueError("clean_theme_ids: id phải duy nhất và không thiếu")
    for col in ("Loan Theme ID", "Loan Theme Type"):
        out[col] = out[col].astype("string").str.strip().replace("", pd.NA)
    _report("clean_theme_ids", df, out)
    print(f"  thiếu Loan Theme ID: {out['Loan Theme ID'].isna().sum():,}")
    return out


def clean_mpi(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ MPI cấp vùng, bỏ dòng trống/cấp quốc gia; không nội suy MPI.

    Bản tích hợp theo kế hoạch của Duy, cần đối chiếu với nhánh merge_data.
    """
    required = {"LocationName", "MPI", "lat", "lon"}
    if not required.issubset(df.columns):
        raise ValueError(f"clean_mpi: thiếu cột {sorted(required - set(df.columns))}")
    out = df.copy()
    out["LocationName"] = fix_mpi_region_names(
        out["LocationName"].astype("string").str.strip().replace("", pd.NA)
    )
    out["MPI"] = pd.to_numeric(out["MPI"], errors="raise")
    out = out.dropna(subset=["LocationName", "MPI"]).copy()
    if not out["LocationName"].is_unique:
        raise ValueError("clean_mpi: LocationName trùng sau chuẩn hóa; không thể nối many_to_one")
    if not out["MPI"].between(0, 1).all():
        raise ValueError("clean_mpi: MPI phải thuộc [0, 1]")
    for col, limit in (("lat", 90), ("lon", 180)):
        values = pd.to_numeric(out[col], errors="coerce")
        out[col] = values.where(values.between(-limit, limit))
    out = out.drop(columns="geo", errors="ignore")
    _report("clean_mpi", df, out)
    return out
