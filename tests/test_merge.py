import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.cleaning import clean_mpi, clean_theme_ids, clean_themes_region
from src.merge import build_dataset, build_regional_dataset, merge_kiva_pipeline
from test_clean_loans import sample


def tables():
    return dict(
        loans=pd.DataFrame({"id": [1, 2, 3], "partner_id": [10, 99, None],
                            "region": [" a ", "b", None], "country": ["Kenya"] * 3}, index=[8, 2, 9]),
        theme_ids=pd.DataFrame({"id": [1, 2], "Partner ID": [10, 10], "Loan Theme ID": ["A", "A"],
                                "Loan Theme Type": ["Original", "Original"]}),
        themes_region=pd.DataFrame({"Partner ID": [10] * 3, "Loan Theme ID": ["A"] * 3,
                                    "region": ["a", "b", "c"], "mpi_region": ["X", "X", "Y"],
                                    "country": ["Kenya"] * 3, "ISO": ["KEN"] * 3,
                                    "forkiva": [True] * 3, "rural_pct": [.2, None, .8],
                                    "amount": [100, 200, 300], "number": [1, 2, 3]}),
        mpi=pd.DataFrame({"LocationName": ["X", "Y"], "MPI": [.2, .6],
                          "world_region": ["Africa"] * 2, "lat": [0., None], "lon": [37., None]}),
    )


def build(parts):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_dataset(**parts)


class MergeTests(unittest.TestCase):
    def test_preserves_loans_and_uses_exact_triplet_not_pair_mean(self):
        parts = tables()
        originals = {k: v.copy(deep=True) for k, v in parts.items()}
        out = build(parts)
        self.assertEqual(out.id.tolist(), [1, 2, 3])
        self.assertEqual(out.index.tolist(), [8, 2, 9])
        self.assertEqual(out.loc[8, "MPI"], .2)  # Không phải trung bình .4 của cặp.
        self.assertTrue(out.loc[8, "region_triplet_matched"])
        self.assertTrue(out.loc[2, "theme_partner_mismatch"])
        self.assertFalse(out.loc[2, "region_triplet_matched"])  # Dùng partner khoản vay 99.
        self.assertFalse(out.loc[9, "mpi_matched"])
        self.assertTrue(pd.isna(out.loc[9, "MPI"]))
        self.assertNotIn("mpi_mean", out)
        for key in parts:
            pd.testing.assert_frame_equal(parts[key], originals[key])

    def test_duplicate_right_keys_fail_instead_of_fanout(self):
        for key in ("theme_ids", "mpi", "themes_region"):
            parts = tables()
            parts[key] = pd.concat([parts[key], parts[key].iloc[[0]]], ignore_index=True)
            with self.subTest(key=key), self.assertRaises(ValueError):
                build(parts)

    def test_matched_region_without_mpi_is_not_imputed(self):
        parts = tables()
        parts["themes_region"]["mpi_region"] = "KEN"
        out = build(parts)
        self.assertTrue(out.MPI.isna().all())
        self.assertTrue(out.loc[8, "region_triplet_matched"])
        self.assertFalse(out.loc[8, "mpi_matched"])

    def test_missing_region_key_cannot_match_missing_loan_key(self):
        for col in ("Partner ID", "Loan Theme ID", "region"):
            parts = tables()
            parts["themes_region"].loc[0, col] = None
            with self.subTest(col=col), self.assertRaises(ValueError):
                build(parts)

    def test_country_mismatch_fails(self):
        parts = tables()
        parts["themes_region"].loc[0, "country"] = "Uganda"
        with self.assertRaisesRegex(ValueError, "khác quốc gia"):
            build(parts)

    def test_regional_output_keeps_missing_rural_pct_and_coords(self):
        parts = tables()
        with contextlib.redirect_stdout(io.StringIO()):
            regional = build_regional_dataset(themes_region=parts["themes_region"], mpi=parts["mpi"])
        self.assertEqual(len(regional), 3)
        self.assertEqual(regional.rural_pct.isna().sum(), 1)
        self.assertEqual(regional.mpi_lat.isna().sum(), 1)

    def test_support_cleaners_and_gis_filter(self):
        mpi = pd.DataFrame({"LocationName": ["Sðo Paulo, Brazil", "Valid", None],
                            "MPI": [.1, .2, None], "lat": [1000., 0., 1000.], "lon": [0., 30., 1000.],
                            "country": ["Brazil", "Kenya", None], "geo": ["", "", " (1000, 1000.00) "]})
        before = mpi.copy(deep=True)
        with contextlib.redirect_stdout(io.StringIO()):
            cleaned = clean_mpi(mpi)
            gis = clean_mpi(mpi, require_coords=True)
            themes = clean_theme_ids(tables()["theme_ids"])
        pd.testing.assert_frame_equal(mpi, before)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.iloc[0].LocationName, "São Paulo, Brazil")
        self.assertTrue(cleaned.iloc[0][["lat", "lon"]].isna().all())
        self.assertEqual(gis.LocationName.tolist(), ["Valid"])
        self.assertNotIn("geo", cleaned.columns)
        self.assertEqual(str(themes["Partner ID"].dtype), "Int64")

    def test_wrapper_cleans_loans_and_preserves_na_in_export(self):
        parts = tables()
        raw_loans = sample().assign(region=[" a ", "b", None, "c"])
        regions = parts["themes_region"].assign(country="Namibia", forkiva="Yes", **{
            "Field Partner Name": "Partner", "Loan Theme Type": "Rare label", "sector": "Agriculture"})
        for col in ["geocode_old", "geocode", "names", "geo", "mpi_geo", "LocationName"]:
            regions[col] = None
        # Kiểm tra tránh chia 0, đồng thời giữ nhãn hiếm gốc.
        regions.loc[1, "number"] = 0
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            raw_loans.to_csv(raw_dir / "kiva_loans.csv", index=False)
            parts["theme_ids"].to_csv(raw_dir / "loan_theme_ids.csv", index=False)
            regions.to_csv(raw_dir / "loan_themes_by_region.csv", index=False)
            parts["mpi"].to_csv(raw_dir / "kiva_mpi_region_locations.csv", index=False)
            merged, regional = merge_kiva_pipeline(raw_dir, Path(tmp) / "processed")
            restored = pd.read_csv(Path(tmp) / "processed" / "kiva_merged.csv",
                                   keep_default_na=False, na_values=[""])
            clean_regions = clean_themes_region(regions)
        self.assertEqual(len(merged), 4)
        self.assertEqual(merged.n_borrowers.iloc[0], 3)
        self.assertEqual(merged.country_code.iloc[0], "NA")
        self.assertEqual(restored.country_code.iloc[0], "NA")
        self.assertTrue(merged.invalid_funding_time.iloc[2])
        self.assertTrue(pd.isna(merged.days_to_fund.iloc[2]))
        self.assertTrue(pd.isna(clean_regions.amount_per_loan.iloc[1]))
        self.assertTrue(clean_regions["Loan Theme Type"].eq("Rare label").all())
        self.assertNotIn("Loan Theme Type Grouped", clean_regions)
        self.assertEqual(len(regional), 3)


if __name__ == "__main__":
    unittest.main()
