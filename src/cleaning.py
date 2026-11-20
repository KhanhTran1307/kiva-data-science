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
