"""Nối bộ ba địa bàn theo merge_data của Duy, dùng các hàm làm sạch chung.

build_dataset nhận bốn DataFrame đã sạch và không đọc/ghi file. Wrapper
merge_kiva_pipeline chạy từ CSV; cả notebook và wrapper dùng cùng logic.
MPI là giá trị tra theo địa bàn khớp, không phải hồ sơ trung bình đối tác–chủ đề.
"""

from pathlib import Path

import pandas as pd

from .cleaning import (
    clean_loans,
    clean_mpi,
    clean_theme_ids,
    clean_themes_region,
    clean_themes_region as clean_loan_themes_by_region,
)


def _join(left, right, *, name, indicator, **kwargs):
    out = left.merge(right, how="left", sort=False, indicator=indicator, **kwargs)
    if len(out) != len(left):
        raise ValueError(f"{name}: số dòng thay đổi sau nối")
    matched = out[indicator].eq("both")
    print(f"[{name}] dòng: {len(left):,} -> {len(out):,}; khớp {matched.sum():,}, không khớp {(~matched).sum():,}")
    out[indicator] = matched
    return out


def _region_lookup(themes_region, mpi):
    regions = themes_region.copy()
    regions["Partner ID"] = pd.to_numeric(regions["Partner ID"], errors="raise").astype("Int64")
    for col in ("Loan Theme ID", "region", "mpi_region"):
        regions[col] = regions[col].astype("string").str.strip().replace("", pd.NA)
    keys = ["Partner ID", "Loan Theme ID", "region"]
    if regions[keys].isna().any().any():
        raise ValueError("Bảng vùng có khóa bộ ba thiếu; không được nối missing với missing")
    if regions.duplicated(keys).any():
        raise ValueError("Bảng vùng trùng đối tác–chủ đề–vùng; cần xử lý trước khi nối")
    if mpi.LocationName.isna().any():
        raise ValueError("MPI phải được làm sạch trước khi nối: LocationName thiếu")
    lookup = mpi[["LocationName", "MPI", "world_region", "lat", "lon"]].rename(
        columns={"LocationName": "mpi_region", "lat": "mpi_lat", "lon": "mpi_lon"}
    )
    result = _join(regions, lookup, name="regions -> MPI", indicator="mpi_matched",
                   on="mpi_region", validate="many_to_one")
    unmatched = ~result.mpi_matched
    iso = result.mpi_region.notna() & result.mpi_region.eq(result.ISO).fillna(False)
    print(f"  chưa khớp: mã ISO {(unmatched & iso).sum():,}; thiếu tên vùng {(unmatched & result.mpi_region.isna()).sum():,}")
    return result


def build_regional_dataset(*, themes_region, mpi):
    """Bảng đối tác–chủ đề–vùng có MPI, giữ dòng thiếu rural_pct/tọa độ."""
    lookup = _region_lookup(themes_region, mpi)
    regional = lookup.loc[lookup.MPI.notna()].copy()
    regional["is_mpi_regional"] = True
    print(f"[lọc vùng có MPI] dòng: {len(lookup):,} -> {len(regional):,}; bỏ {len(lookup) - len(regional):,}")
    print(f"  thiếu rural_pct: {regional.rural_pct.isna().sum():,}")
    return regional


def build_dataset(*, loans, theme_ids, themes_region, mpi):
    """Nhận bốn bảng đã sạch; trả bảng khoản vay, giữ thứ tự/index/id.

    Dùng partner_id từ bảng khoản vay theo quyết định của Duy, giữ riêng
    theme_partner_id và các cờ khác mã/khác tình trạng missing để đối soát.
    Không thay MPI thiếu bằng trung bình của cặp đối tác–chủ đề.
    """
    if loans.id.isna().any() or not loans.id.is_unique:
        raise ValueError("loans.id phải duy nhất và không thiếu")
    themes = theme_ids[["id", "Partner ID", "Loan Theme ID", "Loan Theme Type"]].copy()
    themes = themes.rename(columns={"Partner ID": "theme_partner_id"})
    for col in ("id", "theme_partner_id"):
        themes[col] = pd.to_numeric(themes[col], errors="raise").astype("Int64")
    if themes.id.isna().any():
        raise ValueError("theme_ids.id không được thiếu")
    themes["Loan Theme ID"] = themes["Loan Theme ID"].astype("string").str.strip().replace("", pd.NA)
    out = _join(loans, themes, name="loans -> themes", indicator="theme_id_matched",
                on="id", validate="one_to_one")
    out["partner_id"] = pd.to_numeric(out.partner_id, errors="raise").astype("Int64")
    out["region"] = out.region.astype("string").str.strip().replace("", pd.NA)
    out["theme_partner_mismatch"] = (
        out.partner_id.notna() & out.theme_partner_id.notna()
        & out.partner_id.ne(out.theme_partner_id)
    ).fillna(False)
    out["theme_partner_missing_mismatch"] = out.partner_id.isna() ^ out.theme_partner_id.isna()

    lookup = _region_lookup(themes_region, mpi).rename(columns={
        "Partner ID": "partner_id", "country": "regional_country",
        "amount": "theme_regional_amount", "number": "theme_regional_number",
    })
    columns = ["partner_id", "Loan Theme ID", "region", "regional_country", "forkiva",
               "rural_pct", "theme_regional_amount", "theme_regional_number", "mpi_region",
               "MPI", "world_region", "mpi_lat", "mpi_lon", "mpi_matched"]
    out = _join(out, lookup[columns], name="loans -> regional triplet",
                indicator="region_triplet_matched", on=["partner_id", "Loan Theme ID", "region"],
                validate="many_to_one")
    # Không coi việc trùng tên địa bàn là đủ nếu hai bảng ghi quốc gia khác nhau.
    wrong_country = (out.region_triplet_matched & out.country.notna()
                     & out.regional_country.notna() & out.country.ne(out.regional_country))
    if wrong_country.any():
        raise ValueError(f"Nối bộ ba khác quốc gia ở {wrong_country.sum()} khoản vay; cần đối soát khóa")
    out["mpi_matched"] = out["mpi_matched"].astype("boolean").fillna(False).astype(bool)
    if len(out) != len(loans) or not out.id.is_unique or out.id.tolist() != loans.id.tolist():
        raise ValueError("Danh sách/thứ tự khoản vay thay đổi sau nối")
    out.index = loans.index.copy()
    print(f"  có MPI theo địa bàn khớp: {out.MPI.notna().sum():,}/{len(out):,}")
    print(f"  khác mã đối tác: {out.theme_partner_mismatch.sum():,}; chỉ một bên có mã: {out.theme_partner_missing_mismatch.sum():,}")
    print(f"  thiếu rural_pct: {out.rural_pct.isna().sum():,}")
    return out


def write_datasets(loans, regional, processed_dir):
    """Xuất hai CSV chuẩn và kiểm tra id/mã quốc gia trước khi thay file khoản vay."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / "kiva_merged.csv"
    temporary = path.with_suffix(".csv.tmp")
    loans.to_csv(temporary, index=False)
    restored = pd.read_csv(temporary, keep_default_na=False, na_values=[""],
                           usecols=["id", "country_code"],
                           dtype={"id": "Int64", "country_code": "string"})
    if not restored.id.is_unique or restored.id.tolist() != loans.id.tolist():
        raise ValueError("CSV xuất ra không bảo toàn id")
    pd.testing.assert_series_equal(restored.country_code.reset_index(drop=True),
                                   loans.country_code.astype("string").reset_index(drop=True))
    temporary.replace(path)
    region_path = processed_dir / "regional_loans_mpi.csv"
    region_temp = region_path.with_suffix(".csv.tmp")
    regional.to_csv(region_temp, index=False)
    region_temp.replace(region_path)
    print(f"Đã xuất {path.name}: {len(loans):,} dòng × {loans.shape[1]} cột; {region_path.name}: {len(regional):,} dòng")


def merge_kiva_pipeline(raw_dir, processed_dir):
    """Wrapper của Duy sau tích hợp: đọc thô -> bốn hàm sạch -> nối -> xuất.

    Trả (loans_merged, regional). Chạy CLI bằng python -m src.merge.
    """
    raw_dir = Path(raw_dir)
    def read(name):
        return pd.read_csv(raw_dir / name, keep_default_na=False, na_values=[""])
    loans = clean_loans(read("kiva_loans.csv"))
    themes = clean_theme_ids(read("loan_theme_ids.csv"))
    regions = clean_themes_region(read("loan_themes_by_region.csv"))
    mpi = clean_mpi(read("kiva_mpi_region_locations.csv"))
    merged = build_dataset(loans=loans, theme_ids=themes, themes_region=regions, mpi=mpi)
    regional = build_regional_dataset(themes_region=regions, mpi=mpi)
    write_datasets(merged, regional, processed_dir)
    return merged, regional


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    merge_kiva_pipeline(root / "data" / "raw", root / "data" / "processed")
