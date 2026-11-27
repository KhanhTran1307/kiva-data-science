"""Chênh lệch giữa hai phía của một cờ (ví dụ MPI >= 0,20) theo tầng, và bootstrap theo cụm.

Mọi thống kê là tỷ số của các tổng trong từng cặp (cụm, nhóm), nên chỉ cần gộp bảng dòng
một lần bằng aggregate_by_cluster, rồi tính mẫu gốc và mọi vòng bootstrap trên bảng gộp
bằng phép cộng theo nhóm trên ma trận số lần chọn. Kết quả trùng với việc lặp lại các dòng theo số lần chọn cụm.
"""

import numpy as np
import pandas as pd

SUM_COLUMNS = ["n_high", "s_high", "n_low", "s_low"]


def aggregate_by_cluster(df, cluster_col, group_col, flag_col, y_col, weight_col=None):
    """Bảng 4 tổng (n_high, s_high, n_low, s_low) cho mỗi cặp (cluster, group).

    group_col=None gộp toàn bộ thành một nhóm. Phía "high" là các dòng có flag_col đúng.
    weight_col=None đếm mỗi dòng bằng 1; khi có weight_col, n = Σ w và s = Σ w·y.
    """
    y = df[y_col].astype(float)
    if y.isna().any() or df[cluster_col].isna().any():
        raise ValueError(f"{y_col} hoặc {cluster_col} có giá trị thiếu")
    if weight_col is None:
        w = pd.Series(1.0, index=df.index)
    else:
        w = df[weight_col].astype(float)
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError(f"{weight_col} có giá trị thiếu, vô cực hoặc âm")
    flag = df[flag_col].astype(bool)
    group = df[group_col] if group_col else pd.Series("toàn bộ", index=df.index)
    keys = [df[cluster_col].rename("cluster"), group.rename("group")]
    return pd.DataFrame({
        "n_high": w.where(flag, 0.0).groupby(keys).sum(),
        "s_high": (w * y).where(flag, 0.0).groupby(keys).sum(),
        "n_low": w.where(~flag, 0.0).groupby(keys).sum(),
        "s_low": (w * y).where(~flag, 0.0).groupby(keys).sum(),
    })


def cluster_bootstrap_weights(n_clusters, n_boot, seed):
    """Ma trận n_boot × n_clusters: số lần mỗi cụm được chọn khi rút có hoàn lại n_clusters cụm."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_boot)


def gap_from_sums(agg, weights=None):
    """Δ(w), Δ(u) của Δ_g = ȳ_high − ȳ_low cho mỗi vòng; cùng đơn vị với y.

    weights: ma trận B × P, cột theo thứ tự agg.index.unique("cluster"); None là mẫu gốc
    (mọi cụm chọn 1 lần) và khi đó trả thêm cột median. Trong mỗi vòng, nhóm thiếu một
    phía bị bỏ. Δ(w) lấy trọng số n_g = n_high + n_low. Khi nhóm chính là cụm (tầng trong
    đối tác), cụm chọn k lần được tính là k nhóm trong Δ(u); ngược lại mỗi nhóm tính 1 lần.
    """
    cluster_ids = agg.index.get_level_values("cluster")
    group_ids = agg.index.get_level_values("group")
    clusters = cluster_ids.unique()
    w = np.ones((1, len(clusters))) if weights is None else np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] != len(clusters):
        raise ValueError(f"weights phải có {len(clusters)} cột (số cụm), nhận {w.shape}")

    # Cộng các dòng cùng nhóm bằng reduceat trên dòng đã sắp theo nhóm, không dùng phép nhân
    # ma trận: BLAS của env kiva trên Windows làm Python sập (0xc06d007f) khi nhân ma trận.
    row_group, groups = pd.factorize(group_ids)
    order = np.argsort(row_group, kind="stable")
    starts = np.searchsorted(row_group[order], np.arange(len(groups)))

    def group_sum(x):
        return np.add.reduceat(x[:, order], starts, axis=1)  # B × số nhóm

    w_rows = w[:, clusters.get_indexer(cluster_ids)]  # B × số dòng agg
    n_high, s_high, n_low, s_low = (group_sum(w_rows * agg[c].to_numpy(float)) for c in SUM_COLUMNS)

    valid = (n_high > 0) & (n_low > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.where(valid, s_high / n_high - s_low / n_low, 0.0)
    n = np.where(valid, n_high + n_low, 0.0)
    groups_are_clusters = bool((cluster_ids == group_ids).all())
    count = np.where(valid, group_sum(w_rows) if groups_are_clusters else 1.0, 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "delta_w": (n * delta).sum(axis=1) / n.sum(axis=1),
            "delta_u": (count * delta).sum(axis=1) / count.sum(axis=1),
            "n_groups": valid.sum(axis=1),
            "n_loans": n.sum(axis=1),
        })
    if weights is None:
        out["median"] = np.median(delta[0][valid[0]]) if valid.any() else np.nan
    return out
