"""Bảng gộp + nhân ma trận phải cho cùng kết quả với tính trực tiếp trên bảng dòng."""

import unittest

import numpy as np
import pandas as pd

from src.stats_utils import aggregate_by_cluster, cluster_bootstrap_weights, gap_from_sums


def rows():
    # Đối tác 1 hoạt động ở hai nước; nước C và đối tác 4 chỉ có một phía; y là tỷ lệ.
    return pd.DataFrame({
        "partner": [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4],
        "country": ["A", "A", "B", "B", "A", "A", "A", "B", "B", "B", "C", "C", "C"],
        "high": [True, False, True, False, True, False, False, True, True, False, True, True, True],
        "y": [1.0, 0.5, 0.0, 1.0, 0.25, 1.0, 0.75, 0.0, 1.0, 1.0, 0.5, 1.0, 0.0],
    })


def direct(data, group_col):
    """Δ(w), Δ(u), trung vị tính thẳng từ bảng dòng."""
    keys = data[group_col] if group_col else pd.Series(0, index=data.index)
    means = data.groupby([keys, data["high"]])["y"].mean().unstack().dropna()
    delta = means[True] - means[False]
    n = keys.value_counts().reindex(delta.index)
    return (n * delta).sum() / n.sum(), delta.mean(), delta.median()


def repeat_clusters(data, counts, clusters, group_is_cluster):
    """Lặp mỗi cụm đúng số lần chọn; mỗi bản sao là một cụm mới."""
    parts = []
    for cluster, k in zip(clusters, counts):
        for copy in range(k):
            part = data[data["partner"] == cluster].copy()
            part["partner"] = f"{cluster}-{copy}"
            parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    return out, ("partner" if group_is_cluster else "country")


class StatsUtilsTests(unittest.TestCase):
    def test_point_estimate_matches_rows(self):
        data = rows()
        for group_col in (None, "country", "partner"):
            agg = aggregate_by_cluster(data, "partner", group_col, "high", "y")
            got = gap_from_sums(agg).iloc[0]
            want = direct(data, group_col)
            np.testing.assert_allclose([got.delta_w, got.delta_u, got["median"]], want)

    def test_bootstrap_matches_repeated_rows(self):
        data = rows()
        for group_col in ("country", "partner"):
            agg = aggregate_by_cluster(data, "partner", group_col, "high", "y")
            clusters = agg.index.unique("cluster")
            weights = np.array([[2, 0, 1, 1], [0, 1, 3, 0], [1, 2, 0, 1]])
            got = gap_from_sums(agg, weights)
            for b, counts in enumerate(weights):
                repeated, col = repeat_clusters(data, counts, clusters, group_col == "partner")
                want_w, want_u, _ = direct(repeated, col)
                np.testing.assert_allclose([got.delta_w[b], got.delta_u[b]], [want_w, want_u])

    def test_round_without_both_sides_is_nan(self):
        agg = aggregate_by_cluster(rows(), "partner", "partner", "high", "y")
        got = gap_from_sums(agg, np.array([[0, 0, 0, 4]]))  # chỉ đối tác 4, một phía
        self.assertTrue(np.isnan(got.delta_w[0]))
        self.assertEqual(got.n_groups[0], 0)

    def test_weights_shape_and_seed(self):
        w = cluster_bootstrap_weights(7, 50, seed=3)
        self.assertEqual(w.shape, (50, 7))
        self.assertTrue((w.sum(axis=1) == 7).all())
        np.testing.assert_array_equal(w, cluster_bootstrap_weights(7, 50, seed=3))
        with self.assertRaises(ValueError):
            gap_from_sums(aggregate_by_cluster(rows(), "partner", None, "high", "y"), w)

    def test_missing_values_fail(self):
        data = rows()
        data.loc[0, "y"] = np.nan
        with self.assertRaises(ValueError):
            aggregate_by_cluster(data, "partner", None, "high", "y")

    def test_unit_weight_col_matches_unweighted(self):
        data = rows().assign(w=1)
        for group_col in (None, "country", "partner"):
            unweighted = aggregate_by_cluster(data, "partner", group_col, "high", "y")
            unit_weighted = aggregate_by_cluster(data, "partner", group_col, "high", "y", weight_col="w")
            pd.testing.assert_frame_equal(unit_weighted, unweighted)
            pd.testing.assert_frame_equal(gap_from_sums(unit_weighted), gap_from_sums(unweighted))

    def test_integer_weights_match_repeated_rows(self):
        data = rows().assign(w=[3, 1, 2, 4, 1, 2, 3, 5, 1, 2, 3, 2, 1])
        expanded = data.loc[data.index.repeat(data["w"])].reset_index(drop=True)
        weights = np.array([[2, 0, 1, 1], [0, 1, 3, 0], [1, 2, 0, 1]])
        for group_col in (None, "country", "partner"):
            agg_w = aggregate_by_cluster(data, "partner", group_col, "high", "y", weight_col="w")
            agg_rep = aggregate_by_cluster(expanded, "partner", group_col, "high", "y")
            pd.testing.assert_frame_equal(agg_w, agg_rep)
            pd.testing.assert_frame_equal(gap_from_sums(agg_w), gap_from_sums(agg_rep))
            pd.testing.assert_frame_equal(gap_from_sums(agg_w, weights), gap_from_sums(agg_rep, weights))

    def test_invalid_weight_col_fails(self):
        for bad_val in (-1.0, np.nan, np.inf):
            data = rows().assign(w=1.0)
            data.loc[0, "w"] = bad_val
            with self.assertRaises(ValueError):
                aggregate_by_cluster(data, "partner", None, "high", "y", weight_col="w")


if __name__ == "__main__":
    unittest.main()
