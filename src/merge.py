"""Nối dữ liệu đã sạch, giữ một dòng cho mỗi khoản vay.

Bản tích hợp trên clean_loans theo phân công nhóm; chưa phải code từ merge_data
của Duy. Giao diện nhận bốn bảng đã sạch và trả một DataFrame.
"""

import pandas as pd


def _join(left, right, *, name, indicator, **kwargs):
    out = left.merge(right, how="left", sort=False, indicator=indicator, **kwargs)
    if len(out) != len(left):
        raise ValueError(f"{name}: số dòng tăng sau nối")
    matched = out[indicator].eq("both")
    print(f"[{name}] dòng: {len(left):,} -> {len(out):,}; khớp {matched.sum():,}, không khớp {(~matched).sum():,}")
    out[indicator] = matched
    return out


def build_dataset(*, loans, theme_ids, themes_region, mpi):
    """Nối bốn bảng đã sạch, không tự gọi lại các hàm clean_*.

    MPI trung bình/trung vị là hồ sơ cặp đối tác–chủ đề trên các vùng MPI
    phân biệt có dữ liệu, không phải MPI thực tế của từng người vay.
    Không điền MPI thiếu và không gộp nhãn ML từ toàn bộ dữ liệu.
    """
    if loans.id.isna().any() or not loans.id.is_unique:
        raise ValueError("build_dataset: loans.id phải duy nhất và không thiếu")
    themes = theme_ids[["id", "Partner ID", "Loan Theme ID", "Loan Theme Type"]].copy()
    themes = themes.rename(columns={"Partner ID": "theme_partner_id"})
    for col in ("id", "theme_partner_id"):
        themes[col] = pd.to_numeric(themes[col], errors="raise").astype("Int64")
    if themes.id.isna().any():
        raise ValueError("build_dataset: theme_ids.id không được thiếu")
    themes["Loan Theme ID"] = themes["Loan Theme ID"].astype("string").str.strip().replace("", pd.NA)

    regions = themes_region.copy()
    regions["Partner ID"] = pd.to_numeric(regions["Partner ID"], errors="raise").astype("Int64")
    regions["Loan Theme ID"] = regions["Loan Theme ID"].astype("string").str.strip().replace("", pd.NA)
    keys = ["Partner ID", "Loan Theme ID"]
    if regions[keys].isna().any().any():
        raise ValueError("build_dataset: bảng vùng có khóa đối tác/chủ đề thiếu")
    if regions.duplicated(keys + ["region"]).any():
        raise ValueError("build_dataset: trùng đối tác–chủ đề–vùng; cần kiểm tra trước khi cộng vốn")
    if mpi.LocationName.isna().any():
        raise ValueError("build_dataset: MPI cần loại dòng thiếu LocationName trước khi nối")

    regions = _join(
        regions, mpi[["LocationName", "MPI"]], name="regions -> MPI",
        indicator="mpi_matched", left_on="mpi_region", right_on="LocationName",
        validate="many_to_one",
    )
    profile = regions.groupby(keys, as_index=False).agg(
        n_regions=("region", "nunique"),
        region_total_amount=("amount", lambda s: s.sum(min_count=1)),
        region_total_number=("number", lambda s: s.sum(min_count=1)),
        region_mpi_coverage=("mpi_matched", "mean"),
    )
    # Tránh lặp trọng số MPI khi nhiều địa bàn cùng nằm trong một vùng MPI.
    unique_mpi = regions.dropna(subset=["MPI"]).drop_duplicates(keys + ["mpi_region"])
    mpi_profile = unique_mpi.groupby(keys, as_index=False).agg(
        mpi_mean=("MPI", "mean"), mpi_median=("MPI", "median"),
        n_mpi_regions=("mpi_region", "nunique"),
    )
    profile = profile.merge(mpi_profile, how="left", on=keys, validate="one_to_one")
    profile["n_mpi_regions"] = profile["n_mpi_regions"].fillna(0).astype("Int64")
    profile["region_amount_per_loan"] = (
        profile.region_total_amount / profile.region_total_number.where(profile.region_total_number.gt(0))
    )
    profile = profile.rename(columns={"Partner ID": "theme_partner_id"})
    print(f"[gộp vùng] dòng: {len(regions):,} -> {len(profile):,} cặp đối tác–chủ đề")

    out = _join(loans, themes, name="loans -> themes", indicator="theme_id_matched", on="id", validate="one_to_one")
    out["theme_partner_mismatch"] = (
        out.partner_id.notna() & out.theme_partner_id.notna()
        & out.partner_id.ne(out.theme_partner_id)
    ).fillna(False)
    out = _join(out, profile, name="loans -> region profile", indicator="region_profile_matched",
                on=["theme_partner_id", "Loan Theme ID"], validate="many_to_one")
    if not out.id.is_unique or out.id.tolist() != loans.id.tolist():
        raise ValueError("build_dataset: id/thứ tự khoản vay thay đổi")
    out.index = loans.index.copy()
    print(f"  khoản vay có MPI hồ sơ: {out.mpi_mean.notna().sum():,}/{len(out):,}")
    print(f"  khác partner_id giữa hai bảng: {out.theme_partner_mismatch.sum():,}")
    return out
