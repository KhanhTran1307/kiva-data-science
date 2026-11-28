"""Chênh lệch giữa hai phía của một cờ (ví dụ MPI >= 0,20) theo tầng, và bootstrap theo cụm.

Mọi thống kê là tỷ số của các tổng trong từng cặp (cụm, nhóm), nên chỉ cần gộp bảng dòng
một lần bằng aggregate_by_cluster. Mỗi vòng bootstrap nhân 4 tổng của từng cụm với số lần
cụm được chọn rồi cộng theo nhóm (np.bincount), trên bảng gộp vài trăm dòng thay vì bảng gốc.
Không dùng phép nhân ma trận vì BLAS của env kiva trên Windows có thể làm Python sập. Kết quả
trùng với việc lặp lại các dòng theo số lần chọn cụm (tests/test_stats_utils.py).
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
    clusters = cluster_ids.unique()
    rounds = np.ones((1, len(clusters))) if weights is None else np.asarray(weights, dtype=float)
    if rounds.ndim != 2 or rounds.shape[1] != len(clusters):
        raise ValueError(f"weights phải có {len(clusters)} cột (số cụm), nhận {rounds.shape}")
    group_ids = agg.index.get_level_values("group")
    groups_are_clusters = bool((cluster_ids == group_ids).all())
    # Đổi tên cụm và tên nhóm của từng dòng agg thành số thứ tự 0, 1, 2, ...
    cluster_code = clusters.get_indexer(cluster_ids)
    group_code, groups = pd.factorize(group_ids)
    values = agg[SUM_COLUMNS].to_numpy(float)

    def group_sum(x):
        """Cộng các dòng có cùng nhóm (bincount cộng x theo mã nhóm)."""
        return np.bincount(group_code, weights=x, minlength=len(groups))

    rows = []
    for times in rounds:  # mỗi dòng của weights là một vòng bootstrap
        k = times[cluster_code]  # số lần cụm của mỗi dòng được chọn
        # Cụm được chọn k lần thì 4 tổng của nó được cộng k lần.
        n_high, s_high, n_low, s_low = (group_sum(k * values[:, j]) for j in range(4))
        both = (n_high > 0) & (n_low > 0)  # bỏ nhóm thiếu một phía MPI
        delta = s_high[both] / n_high[both] - s_low[both] / n_low[both]
        n = n_high[both] + n_low[both]
        # Tầng trong đối tác: đối tác chọn k lần là k nhóm. Tầng khác: mỗi nhóm tính 1 lần.
        count = group_sum(k)[both] if groups_are_clusters else np.ones(len(delta))
        empty = len(delta) == 0
        rows.append({
            "delta_w": np.nan if empty else (n * delta).sum() / n.sum(),
            "delta_u": np.nan if empty else (count * delta).sum() / count.sum(),
            "n_groups": len(delta),
            "n_loans": n.sum(),
            "median": np.nan if empty else np.median(delta),
        })
    out = pd.DataFrame(rows)
    return out if weights is None else out.drop(columns="median")
