import contextlib
import io
import unittest

import pandas as pd

from src.cleaning import clean_mpi, clean_theme_ids
from src.merge import build_dataset


def tables():
    return dict(
        loans=pd.DataFrame({"id": [1, 2, 3], "partner_id": [10, 99, None]}, index=[8, 2, 9]),
        theme_ids=pd.DataFrame({"id": [1, 2], "Partner ID": [10, 10], "Loan Theme ID": ["A", "A"], "Loan Theme Type": ["Original", "Original"]}),
        themes_region=pd.DataFrame({"Partner ID": [10, 10, 10], "Loan Theme ID": ["A"] * 3,
                                    "region": ["a", "b", "c"], "mpi_region": ["X", "X", "Y"],
                                    "amount": [100, 200, 300], "number": [1, 2, 3]}),
        mpi=pd.DataFrame({"LocationName": ["X", "Y"], "MPI": [.2, .6]}),
    )


def build(parts):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_dataset(**parts)


class MergeTests(unittest.TestCase):
    def test_preserves_loans_and_aggregates_before_join(self):
        parts = tables()
        originals = {k: v.copy(deep=True) for k, v in parts.items()}
        out = build(parts)
        self.assertEqual(out.id.tolist(), [1, 2, 3])
        self.assertEqual(out.index.tolist(), [8, 2, 9])
        self.assertEqual(out.loc[8, "n_regions"], 3)
        self.assertAlmostEqual(out.loc[8, "mpi_mean"], .4)
        self.assertEqual(out.loc[8, "region_amount_per_loan"], 100)
        self.assertTrue(out.loc[2, "theme_partner_mismatch"])
        self.assertFalse(out.loc[9, "region_profile_matched"])
        self.assertTrue(pd.isna(out.loc[9, "mpi_mean"]))
        for key in parts:
            pd.testing.assert_frame_equal(parts[key], originals[key])

    def test_duplicate_right_keys_fail_instead_of_fanout(self):
        for key in ("theme_ids", "mpi", "themes_region"):
            parts = tables()
            parts[key] = pd.concat([parts[key], parts[key].iloc[[0]]], ignore_index=True)
            with self.subTest(key=key), self.assertRaises(ValueError):
                build(parts)

    def test_missing_mpi_is_not_imputed(self):
        parts = tables()
        parts["themes_region"]["mpi_region"] = "ISO"
        out = build(parts)
        self.assertTrue(out.mpi_mean.isna().all())
        self.assertEqual(out.loc[8, "n_mpi_regions"], 0)

    def test_missing_region_key_cannot_match_missing_loan_key(self):
        parts = tables()
        parts["themes_region"].loc[0, "Partner ID"] = None
        with self.assertRaises(ValueError):
            build(parts)

    def test_support_cleaners_preserve_missing_and_remove_nonregions(self):
        mpi = pd.DataFrame({"LocationName": ["Sðo Paulo, Brazil", None, "Country only"],
                            "MPI": [.1, None, None], "lat": [1000, 1000, None], "lon": [0, 1000, None], "geo": ["x"] * 3})
        with contextlib.redirect_stdout(io.StringIO()):
            cleaned = clean_mpi(mpi)
            themes = clean_theme_ids(tables()["theme_ids"])
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.iloc[0].LocationName, "São Paulo, Brazil")
        self.assertTrue(pd.isna(cleaned.iloc[0].lat))
        self.assertNotIn("geo", cleaned.columns)
        self.assertEqual(str(themes["Partner ID"].dtype), "Int64")


if __name__ == "__main__":
    unittest.main()
