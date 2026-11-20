"""Kiểm tra hợp đồng và các trường hợp có thể làm sai phân tích khoản vay."""

import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from src.cleaning import clean_loans


def sample():
    return pd.DataFrame({
        "id": [1, 2, 3, 4], "partner_id": [10, None, 20, 30],
        "country": ["Namibia", "Kenya", "Namibia", "Kenya"],
        "country_code": [None, "KE", "NA", None],
        "borrower_genders": [" Female, male, female ", None, "male", "female"],
        "loan_amount": [100, 100, 100, 100], "funded_amount": [100, 50, 110, 0],
        "posted_time": ["2017-01-01T00:00:00Z"] * 4,
        "funded_time": ["2017-01-08T00:00:00Z", None, "2016-12-31T12:00:00Z", "2017-01-08T12:00:00Z"],
        "disbursed_time": ["2016-12-01"] * 4, "date": ["2017-01-01"] * 4,
    }, index=[9, 2, 17, 4])


def clean(df):
    with contextlib.redirect_stdout(io.StringIO()):
        return clean_loans(df)


class CleanLoansTests(unittest.TestCase):
    def test_preserves_input_rows_and_is_idempotent(self):
        raw = sample()
        before = raw.copy(deep=True)
        result = clean(raw)
        pd.testing.assert_frame_equal(raw, before)
        self.assertEqual(result.index.tolist(), raw.index.tolist())
        self.assertEqual(result.id.tolist(), raw.id.tolist())
        pd.testing.assert_frame_equal(clean(result), result)
        self.assertEqual(str(result.partner_id.dtype), "Int64")

    def test_country_genders_and_time(self):
        result = clean(sample())
        self.assertEqual(result.loc[9, "country_code"], "NA")
        self.assertTrue(pd.isna(result.loc[4, "country_code"]))
        self.assertEqual(result.loc[9, ["n_female", "n_male", "n_borrowers"]].tolist(), [2, 1, 3])
        self.assertTrue(pd.isna(result.loc[2, "n_borrowers"]))
        self.assertEqual(result.loc[9, "days_to_fund"], 7)
        self.assertEqual(result.loc[4, "days_to_fund"], 7.5)
        self.assertTrue(result.loc[17, "invalid_funding_time"])
        self.assertTrue(pd.isna(result.loc[17, "days_to_fund"]))
        self.assertLess(result.loc[17, "funded_time"], result.loc[17, "posted_time"])
        self.assertEqual(result.loc[17, "funding_ratio"], 1.1)
        self.assertTrue(result.loc[17, "is_overfunded"])
        self.assertTrue((result.disbursed_time < result.posted_time).all())

    def test_bad_genders_and_amounts(self):
        raw = sample()
        raw["borrower_genders"] = ["female,", "unknown", "", "MALE, FEMALE"]
        raw["loan_amount"] = [0, -10, np.inf, 100]
        raw["funded_amount"] = [10, 10, 10, -1]
        result = clean(raw)
        self.assertEqual(result.invalid_borrower_genders.tolist(), [True, True, False, False])
        self.assertTrue(result.n_borrowers.iloc[:3].isna().all())
        self.assertTrue(result.invalid_funding_amounts.all())
        self.assertTrue(result.funding_ratio.isna().all())

    def test_missing_or_bad_dates_and_amounts(self):
        raw = sample()
        raw["funded_time"] = ["bad-date", "", None, "2017-01-08T02:00:00+02:00"]
        raw["funded_amount"] = [None, "not-money", np.inf, 20]
        result = clean(raw)
        self.assertTrue(result.days_to_fund.iloc[:3].isna().all())
        self.assertEqual(result.loc[4, "days_to_fund"], 7)
        self.assertTrue(result.invalid_funding_amounts.iloc[:3].all())

    def test_invalid_schema_and_keys_fail(self):
        raw = sample()
        with self.assertRaises(ValueError):
            clean(raw.drop(columns="country"))
        for values in ([1, 1, 3, 4], [1, None, 3, 4], [1, 2.5, 3, 4]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                clean(raw.assign(id=values))
        with self.assertRaises(ValueError):
            clean(raw.assign(partner_id=[10, 20.5, None, 30]))
        with self.assertRaises(ValueError):
            clean(raw.assign(country_code=["WRONG", "KE", "NA", "KE"]))


if __name__ == "__main__":
    unittest.main()
