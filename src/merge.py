"""Pipeline ghép nối và làm sạch dữ liệu Kiva cấp khoản vay và cấp vùng.

Quy ước dữ liệu:
- 'partner_id': Mã đối tác từ bảng giao dịch khoản vay gốc (kiva_loans.csv).
  Đây là giả định được chọn làm định danh đối tác chính thức
  cho các phép nhóm và làm khóa nối địa bàn vì phản ánh nhất quán quốc gia sở tại.
- 'theme_partner_id': Mã đối tác từ bảng phụ trợ loan_theme_ids.csv.
  Được giữ lại nguyên vẹn để phục vụ kiểm toán đối soát và kiểm tra độ nhạy độc lập khi
  có sự lệch mã giữa 2 nguồn dữ liệu. Cả 2 mã này đều không khớp bộ ba với bảng vùng nên
  không ảnh hưởng đến chỉ số MPI được gán.
- 'rural_pct': Tỷ lệ dân cư nông thôn cấp địa bàn. Cột này có giá trị khuyết trong dữ liệu gốc,
  khuyết ở cả bảng vùng sạch và bảng khoản vay đã ghép; gồm các dòng không khớp bộ ba địa bàn
  và các dòng khớp địa bàn nhưng thiếu rural_pct từ nguồn. 
"""

from pathlib import Path
import pandas as pd


def clean_mpi(df: pd.DataFrame, require_coords: bool = False) -> pd.DataFrame:
    """Làm sạch bảng MPI và chuẩn hóa thông tin vị trí vùng nghèo đa chiều.

    Quy tắc xử lý:
    - Loại bỏ bản ghi mang tọa độ giả định (chuỗi geo dạng '(1000.0, 1000.0)' hoặc vĩ độ/kinh độ
      ngoài miền địa lý thực tế) kết hợp với điều kiện khuyết quốc gia.
    - Loại bỏ bản ghi cấp quốc gia khuyết LocationName hoặc MPI.
    - Chuẩn hóa các chuỗi lỗi mã hóa ký tự Latin-1 và loại bỏ cột chuỗi geo.
    - Chuẩn hóa an toàn tọa độ: mọi tọa độ nằm ngoài miền địa lý hợp lệ (vĩ độ [-90, 90], kinh độ [-180, 180])
      đều được chuyển về NaN nhằm bảo vệ an toàn cho bản đồ mà vẫn bảo toàn bản ghi đo lường MPI.
    - Khi require_coords=True: lọc bắt buộc có tọa độ địa lý hợp lệ để phục vụ trực quan hóa bản đồ GIS.
      Mặc định require_coords=False để bảo toàn toàn bộ các vùng có MPI phục vụ ghép nối dữ liệu bảng.

    Tham số:
        df: DataFrame bảng kiva_mpi_region_locations (hoặc đường dẫn Path).
        require_coords: Nếu True, loại bỏ các vùng thiếu tọa độ để phục vụ trực quan hóa bản đồ
            (GIS). Mặc định False để bảo toàn toàn bộ các vùng có MPI cho phép nối bảng.
    """
    if isinstance(df, (str, Path)):
        df = pd.read_csv(df)
    else:
        df = df.copy()

    n_before = len(df)

    # 1. Lọc bản ghi tọa độ giả định không có quốc gia, regex linh hoạt khoảng trắng/số thập phân và kiểm tra miền số
    pattern_dummy_geo = r'^\s*\(\s*1000(?:\.0+)?\s*,\s*1000(?:\.0+)?\s*\)\s*$'
    geo_dummy = df['geo'].astype(str).str.contains(pattern_dummy_geo, regex=True, na=False)
    lat_dummy = (df['lat'].abs() > 90.0) | (df['lon'].abs() > 180.0)
    mask_dummy = (geo_dummy | lat_dummy) & df['country'].isna()

    df_no_dummy = df[~mask_dummy].copy()
    n_no_dummy = len(df_no_dummy)
    print(f"[clean_mpi] lọc tọa độ giả: trước {n_before:,} | sau {n_no_dummy:,} | bỏ {n_before - n_no_dummy:,}")

    # 2. Lọc bản ghi cấp quốc gia thiếu LocationName hoặc thiếu MPI
    mask_valid = df_no_dummy['LocationName'].notna() & df_no_dummy['MPI'].notna()
    df_clean = df_no_dummy[mask_valid].copy()
    n_clean = len(df_clean)
    print(f"[clean_mpi] lọc thiếu LocationName/MPI: trước {n_no_dummy:,} | sau {n_clean:,} | bỏ {n_no_dummy - n_clean:,}")

    # 3. Chuẩn hóa tên vùng lỗi mã hóa ký tự Latin-1 và bỏ cột chuỗi geo
    df_clean['LocationName'] = df_clean['LocationName'].replace({'Sðo Paulo, Brazil': 'São Paulo, Brazil'})
    df_clean['region'] = df_clean['region'].replace({'Sðo Paulo': 'São Paulo'})
    df_clean = df_clean.drop(columns=['geo'], errors='ignore')

    # 4. Chuẩn hóa an toàn tọa độ ngoài miền địa lý về NaN, ngăn rò rỉ tọa độ sai vào bảng kết quả
    invalid_coords = (
        (df_clean['lat'].notna() & ~df_clean['lat'].between(-90.0, 90.0)) |
        (df_clean['lon'].notna() & ~df_clean['lon'].between(-180.0, 180.0))
    )
    n_invalid_coords = invalid_coords.sum()
    if n_invalid_coords > 0:
        print(f"[clean_mpi] đặt tọa độ ngoài miền về NaN: {n_invalid_coords:,} dòng")
        df_clean.loc[invalid_coords, ['lat', 'lon']] = float('nan')

    # 5. Kiểm tra tọa độ hợp lệ
    mask_valid_coords = df_clean['lat'].notna() & df_clean['lon'].notna()
    n_with_coords = mask_valid_coords.sum()
    n_no_coords = len(df_clean) - n_with_coords
    print(f"[clean_mpi] kiểm tra tọa độ: {n_with_coords:,} vùng đủ lat/lon hợp lệ ([-90, 90], [-180, 180]) | {n_no_coords:,} vùng thiếu tọa độ (chỉ có MPI dạng bảng)")

    if require_coords:
        df_clean = df_clean[mask_valid_coords].copy()
        print(f"[clean_mpi] lọc bắt buộc tọa độ hợp lệ (GIS): trước {n_clean:,} | sau {len(df_clean):,} | bỏ {n_no_coords:,}")

    n_unique = df_clean['LocationName'].nunique()
    print(f"[clean_mpi] khóa LocationName: {n_unique:,} unique / {len(df_clean):,} total — {'1-1' if n_unique == len(df_clean) else 'CÓ TRÙNG'}")
    return df_clean


def clean_theme_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu và kiểm tra tính duy nhất của khóa bảng loan_theme_ids."""
    if isinstance(df, (str, Path)):
        df = pd.read_csv(df)
    else:
        df = df.copy()

    n_total = len(df)
    n_unique_id = df['id'].nunique()
    print(f"[clean_theme_ids] khóa id: {n_unique_id:,} unique / {n_total:,} total — {'1-1' if n_unique_id == n_total else 'CÓ TRÙNG'}")

    df['Partner ID'] = df['Partner ID'].astype('Int64')
    n_missing = df['Loan Theme ID'].isna().sum()
    print(f"[clean_theme_ids] thiếu Loan Theme ID: {n_missing:,} ({n_missing / n_total * 100:.2f}%)")
    return df


def clean_loan_themes_by_region(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa tên vùng, kiểu dữ liệu và cờ phân loại bảng loan_themes_by_region."""
    if isinstance(df, (str, Path)):
        df = pd.read_csv(df)
    else:
        df = df.copy()

    df['mpi_region'] = df['mpi_region'].replace({'SÍ\x8do Paulo, Brazil': 'São Paulo, Brazil'})
    df['Partner ID'] = df['Partner ID'].astype('Int64')
    df['forkiva'] = df['forkiva'].map({'Yes': True, 'No': False})
    df['region'] = df['region'].str.strip()

    n_missing_rural = df['rural_pct'].isna().sum()
    if n_missing_rural > 0:
        print(f"[clean_loan_themes_by_region] ghi nhận {n_missing_rural:,} dòng ({n_missing_rural / len(df) * 100:.2f}%) khuyết rural_pct")
    return df


def merge_kiva_pipeline(raw_dir: Path, processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thực thi pipeline ghép nối toàn diện cho cấp vùng và cấp khoản vay Kiva."""
    # 1. Đọc và làm sạch dữ liệu thành phần
    raw_mpi = pd.read_csv(raw_dir / 'kiva_mpi_region_locations.csv')
    mpi_clean = clean_mpi(raw_mpi, require_coords=False)

    raw_theme_ids = pd.read_csv(raw_dir / 'loan_theme_ids.csv')
    theme_ids_clean = clean_theme_ids(raw_theme_ids)

    raw_themes_region = pd.read_csv(raw_dir / 'loan_themes_by_region.csv')
    themes_region_clean = clean_loan_themes_by_region(raw_themes_region)

    # 2. Ghép loan_themes_by_region với MPI qua mpi_region
    mpi_lookup = mpi_clean[['LocationName', 'MPI', 'world_region', 'lat', 'lon']].rename(
        columns={'LocationName': 'mpi_region', 'lat': 'mpi_lat', 'lon': 'mpi_lon'}
    )
    n_th_before = len(themes_region_clean)
    themes_mpi = themes_region_clean.merge(mpi_lookup, on='mpi_region', how='left', validate='many_to_one')
    n_th_after = len(themes_mpi)
    n_th_matched_mpi = themes_mpi['MPI'].notna().sum()
    n_th_unmatched = n_th_after - n_th_matched_mpi

    # Phân loại nhóm chưa khớp: đối chiếu trực tiếp với cột mã ISO chính thức của dữ liệu
    unmatched_sub = themes_mpi[themes_mpi['MPI'].isna()]
    n_missing_mpi_region = unmatched_sub['mpi_region'].isna().sum()
    mask_iso = unmatched_sub['mpi_region'].notna() & (unmatched_sub['mpi_region'] == unmatched_sub['ISO'])
    n_iso_rows = mask_iso.sum()
    n_iso_codes = unmatched_sub.loc[mask_iso, 'mpi_region'].nunique()
    n_other_unmatched = len(unmatched_sub) - n_iso_rows - n_missing_mpi_region

    unmatched_breakdown = f"{n_iso_rows:,} dòng mang mã ISO quốc gia ({n_iso_codes} mã), {n_missing_mpi_region:,} dòng khuyết mpi_region"
    if n_other_unmatched > 0:
        unmatched_breakdown += f", {n_other_unmatched:,} dòng khác"

    print(f"Nối loan_themes_by_region với MPI: trước {n_th_before:,} | sau {n_th_after:,} | bỏ 0 | chênh lệch {n_th_after - n_th_before:,}")
    print(f"  Khớp MPI cấp vùng: {n_th_matched_mpi:,} ({n_th_matched_mpi / n_th_after * 100:.2f}%)")
    print(f"  Chưa khớp MPI: {n_th_unmatched:,} ({n_th_unmatched / n_th_after * 100:.2f}%) (gồm {unmatched_breakdown})")

    # 3. Tạo và xuất bảng dữ liệu cấp vùng sạch
    df_regional = themes_mpi[themes_mpi['MPI'].notna()].copy()
    # Chặn an toàn chia cho 0 khi tính quy mô vốn bình quân
    df_regional['amount_per_loan'] = df_regional['amount'] / df_regional['number'].replace({0: float('nan')})
    # Loại bỏ 5 cột vị trí thô, chuỗi text phi cấu trúc và các cột không mang thông tin phân loại
    cols_to_drop = ['geocode_old', 'geocode', 'names', 'mpi_geo', 'LocationName', 'geo', 'is_mpi_regional']
    df_regional = df_regional.drop(columns=[col for col in cols_to_drop if col in df_regional.columns])
    n_regional = len(df_regional)
    print(f"Lọc bảng vùng sạch: trước {n_th_after:,} | sau {n_regional:,} | bỏ {n_th_after - n_regional:,} (loại bỏ các dòng chưa khớp MPI)")
    n_missing_rural_clean = df_regional['rural_pct'].isna().sum()
    if n_missing_rural_clean > 0:
        print(f"  Lưu ý phân tích bảng vùng sạch: {n_missing_rural_clean:,} dòng ({n_missing_rural_clean / n_regional * 100:.2f}%) khuyết rural_pct")

    # 4. Đọc kiva_loans và thực hiện Phép nối 1: kiva_loans -> loan_theme_ids qua id (1:1)
    df_loans = pd.read_csv(raw_dir / 'kiva_loans.csv')
    n_loans = len(df_loans)
    print(f"[kiva_loans] đọc bảng trung tâm: {n_loans:,} dòng × {len(df_loans.columns)} cột")

    theme_cols = ['id', 'Loan Theme ID', 'Loan Theme Type', 'Partner ID']
    theme_sub = theme_ids_clean[theme_cols].rename(columns={'Partner ID': 'theme_partner_id'})
    merged_step1 = df_loans.merge(theme_sub, on='id', how='left', validate='1:1', indicator='_step1_match')

    n_matched_theme_ids = (merged_step1['_step1_match'] == 'both').sum()
    missing_ids = merged_step1.loc[merged_step1['_step1_match'] == 'left_only', 'id'].tolist()
    n_missing_theme_ids = len(missing_ids)
    n_null_theme_id = merged_step1['Loan Theme ID'].isna().sum()
    n_null_pid_and_theme = (merged_step1['partner_id'].isna() & merged_step1['Loan Theme ID'].isna()).sum()
    merged_step1 = merged_step1.drop(columns=['_step1_match'])

    ids_preview = ', '.join(map(str, missing_ids[:10])) + ('...' if len(missing_ids) > 10 else '')
    n_step1 = len(merged_step1)
    print(f"Phép nối 1 (kiva_loans + loan_theme_ids | id): trước {n_loans:,} | sau {n_step1:,} | bỏ 0 | chênh lệch {n_step1 - n_loans:,}")
    print(f"  Khớp ID trong loan_theme_ids: {n_matched_theme_ids:,} ({n_matched_theme_ids / n_loans * 100:.2f}%)")
    print(f"  Khuyết ID trong loan_theme_ids: {n_missing_theme_ids:,} khoản vay (mã: {ids_preview})")
    print(f"  Tổng khoản vay thiếu Loan Theme ID: {n_null_theme_id:,} ({n_null_theme_id / n_loans * 100:.2f}%) (trong đó {n_null_pid_and_theme:,} dòng đồng thời khuyết partner_id)")

    # Xử lý và ghi nhận các khoản vay lệch Partner ID giữa kiva_loans và loan_theme_ids
    merged_step1['partner_id'] = merged_step1['partner_id'].astype('Int64')
    merged_step1['region'] = merged_step1['region'].str.strip()

    pid_loans = merged_step1['partner_id']
    pid_theme = merged_step1['theme_partner_id']
    diff_values = pid_loans.notna() & pid_theme.notna() & (pid_loans != pid_theme).fillna(False)
    diff_null = pid_loans.isna() ^ pid_theme.isna()
    diff_total = diff_values | diff_null

    n_diff_val = diff_values.sum()
    n_diff_null = diff_null.sum()
    n_diff_total = diff_total.sum()

    print(f"[kiva_loans] ghi nhận {n_diff_total:,} khoản vay lệch partner_id giữa 2 bảng nguồn "
          f"({n_diff_val:,} dòng khác mã, {n_diff_null:,} dòng chỉ một bên có mã):")
    print("  -> Giả định: chọn 'partner_id' (từ kiva_loans) làm định danh đối tác chính thức")
    print("     vì nhất quán với quốc gia sở tại; 'theme_partner_id' được lưu để đối soát độc lập.")

    # 5. Kiểm tra tính duy nhất của bộ ba khóa trong bảng vùng tra cứu
    n_triplet_dups = themes_mpi.duplicated(subset=['Partner ID', 'Loan Theme ID', 'region']).sum()
    print(f"Kiểm tra tính duy nhất của bộ ba khóa trong bảng vùng: {n_triplet_dups} dòng trùng / {len(themes_mpi):,} dòng — {'khóa duy nhất (đảm bảo quan hệ nhiều-một, fan-out = 0)' if n_triplet_dups == 0 else 'CÓ TRÙNG LẶP KHÓA'}")

    # 6. Phép nối 2: nối theo bộ ba khóa dùng indicator để đếm chính xác số dòng khớp khóa
    themes_for_loans = themes_mpi.rename(columns={
        'Partner ID': 'partner_id',
        'amount': 'theme_regional_amount',
        'number': 'theme_regional_number'
    })
    region_merge_cols = [
        'partner_id', 'Loan Theme ID', 'region', 'forkiva', 'rural_pct',
        'theme_regional_amount', 'theme_regional_number',
        'mpi_region', 'MPI', 'world_region'
    ]
    df_final = merged_step1.merge(
        themes_for_loans[region_merge_cols],
        on=['partner_id', 'Loan Theme ID', 'region'],
        how='left',
        validate='many_to_one',
        indicator='_matched_triplet'
    )
    n_final = len(df_final)

    n_matched_triplet = (df_final['_matched_triplet'] == 'both').sum()
    n_has_mpi_region = df_final['mpi_region'].notna().sum()
    n_matched_mpi = df_final['MPI'].notna().sum()

    print(f"Phép nối 2 (kiva_loans + themes_mpi | partner_id + Loan Theme ID + region): trước {n_step1:,} | sau {n_final:,} | bỏ 0 | chênh lệch {n_final - n_step1:,}")
    print(f"  Khớp bộ ba khóa (indicator): {n_matched_triplet:,} ({n_matched_triplet / n_final * 100:.2f}%)")
    print(f"  Có tên mpi_region: {n_has_mpi_region:,} ({n_has_mpi_region / n_final * 100:.2f}%)")
    print(f"  Gắn được MPI cấp vùng chính xác: {n_matched_mpi:,} ({n_matched_mpi / n_final * 100:.2f}%)")

    # Bỏ cột indicator trước khi lưu
    df_final = df_final.drop(columns=['_matched_triplet'])

    # Ghi nhận tỷ lệ khuyết rural_pct ở cấp khoản vay
    n_missing_rural_loans = df_final['rural_pct'].isna().sum()
    if n_missing_rural_loans > 0:
        print(f"  Lưu ý phân tích khoản vay: {n_missing_rural_loans:,} dòng ({n_missing_rural_loans / n_final * 100:.2f}%) khuyết rural_pct")

    # 7. Xuất kết quả ra thư mục processed
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_regional_path = processed_dir / 'regional_loans_mpi.csv'
    df_regional.to_csv(out_regional_path, index=False)
    print(f"Đã lưu bảng vùng sạch: {out_regional_path} ({n_regional:,} dòng × {len(df_regional.columns)} cột)")

    out_loans_path = processed_dir / 'kiva_loans_merged.csv'
    df_final.to_csv(out_loans_path, index=False)
    print(f"Đã lưu bảng khoản vay: {out_loans_path} ({n_final:,} dòng × {len(df_final.columns)} cột)")

    return df_final, df_regional


if __name__ == '__main__':
    base_dir = Path(__file__).resolve().parent.parent
    merge_kiva_pipeline(base_dir / 'data' / 'raw', base_dir / 'data' / 'processed')
