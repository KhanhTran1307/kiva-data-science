"""Pipeline ghép nối và làm sạch dữ liệu Kiva."""

from pathlib import Path
import pandas as pd


def clean_mpi(mpi_path: Path) -> pd.DataFrame:
    """Lọc tọa độ giả, bản ghi thiếu và chuẩn hóa tên vùng trong bảng MPI."""
    df = pd.read_csv(mpi_path)
    n_before = len(df)

    # Lọc tọa độ giả (1000.0, 1000.0) và thiếu quốc gia
    mask_dummy = (df['lat'] == 1000.0) | (df['lon'] == 1000.0) | df['country'].isna()
    df = df[~mask_dummy]
    n_no_dummy = len(df)
    print(f"[clean_mpi] lọc tọa độ giả: trước {n_before:,} | sau {n_no_dummy:,} | bỏ {n_before - n_no_dummy:,}")

    # Lọc bản ghi thiếu LocationName hoặc thiếu MPI
    df = df[df['LocationName'].notna() & df['MPI'].notna()].copy()
    n_clean = len(df)
    print(f"[clean_mpi] lọc thiếu LocationName/MPI: trước {n_no_dummy:,} | sau {n_clean:,} | bỏ {n_no_dummy - n_clean:,}")

    # Chuẩn hóa tên vùng lỗi mã hóa Latin-1
    df['LocationName'] = df['LocationName'].replace({'Sðo Paulo, Brazil': 'São Paulo, Brazil'})
    df['region'] = df['region'].replace({'Sðo Paulo': 'São Paulo'})
    df = df.drop(columns=['geo'], errors='ignore')

    n_unique = df['LocationName'].nunique()
    print(f"[clean_mpi] khóa LocationName: {n_unique:,} unique / {len(df):,} total — {'1-1' if n_unique == len(df) else 'CÓ TRÙNG'}")
    return df


def clean_theme_ids(theme_ids_path: Path) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu và kiểm tra khóa bảng loan_theme_ids."""
    df = pd.read_csv(theme_ids_path)
    n_total = len(df)

    n_unique_id = df['id'].nunique()
    print(f"[clean_theme_ids] khóa id: {n_unique_id:,} unique / {n_total:,} total — {'1-1' if n_unique_id == n_total else 'CÓ TRÙNG'}")

    df['Partner ID'] = df['Partner ID'].astype('Int64')
    n_missing = df['Loan Theme ID'].isna().sum()
    print(f"[clean_theme_ids] thiếu Loan Theme ID: {n_missing:,} ({n_missing / n_total * 100:.2f}%)")
    return df


def clean_loan_themes_by_region(themes_region_path: Path) -> pd.DataFrame:
    """Chuẩn hóa tên vùng và kiểu dữ liệu bảng loan_themes_by_region."""
    df = pd.read_csv(themes_region_path)
    df['mpi_region'] = df['mpi_region'].replace({'SÍ\x8do Paulo, Brazil': 'São Paulo, Brazil'})
    df['Partner ID'] = df['Partner ID'].astype('Int64')
    df['forkiva'] = df['forkiva'].map({'Yes': True, 'No': False})
    return df


def merge_kiva_pipeline(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """Ghép nối 4 bảng dữ liệu Kiva và kiểm soát fan-out."""
    mpi_clean = clean_mpi(raw_dir / 'kiva_mpi_region_locations.csv')
    theme_ids_clean = clean_theme_ids(raw_dir / 'loan_theme_ids.csv')
    themes_region_clean = clean_loan_themes_by_region(raw_dir / 'loan_themes_by_region.csv')

    df_loans = pd.read_csv(raw_dir / 'kiva_loans.csv')
    n_loans = len(df_loans)
    print(f"[kiva_loans] đọc bảng trung tâm: {n_loans:,} dòng × {len(df_loans.columns)} cột")

    # Phép nối 1: kiva_loans -> loan_theme_ids qua khóa id (1:1)
    theme_cols = ['id', 'Loan Theme ID', 'Loan Theme Type', 'Partner ID']
    merged_step1 = df_loans.merge(theme_ids_clean[theme_cols], on='id', how='left', validate='1:1')
    n_step1 = len(merged_step1)
    print(f"Phép nối 1 (kiva_loans + loan_theme_ids | id): trước {n_loans:,} | sau {n_step1:,} | bỏ 0 | chênh lệch {n_step1 - n_loans:,}")

    # Gắn MPI vào loan_themes_by_region
    mpi_cols = mpi_clean[['LocationName', 'MPI', 'world_region']].rename(columns={'LocationName': 'mpi_region'})
    themes_with_mpi = themes_region_clean.merge(mpi_cols, on='mpi_region', how='left', validate='many_to_one')

    # Kiểm tra fan-out trên cặp khóa (Partner ID, Loan Theme ID)
    pair_counts = themes_with_mpi.groupby(['Partner ID', 'Loan Theme ID']).size()
    n_pairs = len(pair_counts)
    n_multi_region = (pair_counts > 1).sum()
    max_regions = pair_counts.max()
    print(f"Kiểm tra fan-out cặp (Partner ID, Loan Theme ID): {n_pairs:,} cặp duy nhất, {n_multi_region:,} cặp thuộc >= 2 vùng ({n_multi_region / n_pairs * 100:.2f}%), tối đa {max_regions:,} vùng/cặp")

    # Gộp đặc trưng vùng theo cặp khóa để ngăn fan-out khi nối với cấp khoản vay
    region_agg = themes_with_mpi.groupby(['Partner ID', 'Loan Theme ID']).agg(
        n_regions=('region', 'count'),
        mpi_mean=('MPI', 'mean'),
        mpi_median=('MPI', 'median'),
        rural_pct_mean=('rural_pct', 'mean'),
        total_regional_amount=('amount', 'sum'),
        total_regional_loans=('number', 'sum')
    ).reset_index()

    # Phép nối 2: merged_step1 -> region_agg qua [Partner ID, Loan Theme ID] (m:1)
    df_final = merged_step1.merge(region_agg, on=['Partner ID', 'Loan Theme ID'], how='left', validate='many_to_one')
    n_final = len(df_final)
    print(f"Phép nối 2 (kiva_loans + hồ sơ vùng gộp | Partner ID + Loan Theme ID): trước {n_step1:,} | sau {n_final:,} | bỏ 0 | chênh lệch {n_final - n_step1:,}")

    n_has_mpi = df_final['mpi_mean'].notna().sum()
    print(f"Số khoản vay có hồ sơ MPI vùng: {n_has_mpi:,} ({n_has_mpi / n_final * 100:.2f}%)")

    # Xuất kết quả
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / 'kiva_loans_merged.csv'
    df_final.to_csv(out_path, index=False)
    print(f"Đã lưu: {out_path} ({n_final:,} dòng × {len(df_final.columns)} cột)")
    return df_final


if __name__ == '__main__':
    base_dir = Path(__file__).resolve().parent.parent
    merge_kiva_pipeline(base_dir / 'data' / 'raw', base_dir / 'data' / 'processed')
