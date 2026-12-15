"""Unit tests for D2C Unit Economics data generation and analytics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analytics import (
    compute_channel_scorecard,
    compute_cohort_retention_matrix,
    compute_discount_cannibalization,
    compute_retention_curves,
    simulate_growth_plan,
)
from src.data_generator import generate_d2c_data


class TestD2CUnitEconomics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.customers, cls.orders = generate_d2c_data(
            output_dir=Path(cls._tmpdir.name), n_customers=4000, seed=42
        )
        cls.scorecard = compute_channel_scorecard(cls.customers, cls.orders)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_determinism_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp2:
            c2, o2 = generate_d2c_data(output_dir=Path(tmp2), n_customers=4000, seed=42)
            pd.testing.assert_frame_equal(self.customers, c2)
            pd.testing.assert_frame_equal(self.orders, o2)

        self.assertEqual(len(self.customers), 4000)
        self.assertEqual(
            set(self.customers["channel"].unique()),
            {"Meta_Ads", "Google_Search", "Influencer", "Organic_Referral"},
        )
        self.assertEqual(
            set(self.customers["promo_tier"].unique()),
            {"No_Promo", "15pct_Off", "30pct_Off"},
        )
        # Reconcile contribution_margin = gross_revenue - discount_given - cogs - shipping_cost
        recomputed_cm = (
            self.orders["gross_revenue"]
            - self.orders["discount_given"]
            - self.orders["cogs"]
            - self.orders["shipping_cost"]
        ).round(2)
        self.assertTrue((self.orders["contribution_margin"] - recomputed_cm).abs().max() < 0.02)

    def test_channel_unit_economics_insights(self) -> None:
        sc = self.scorecard.set_index("Channel")
        # Google_Search and Organic_Referral should deliver >= 3.0x LTV:CAC and < 4-month payback
        for ch in ("Google_Search", "Organic_Referral"):
            self.assertGreaterEqual(sc.loc[ch, "LTV:CAC"], 3.0)
            self.assertLess(sc.loc[ch, "Payback Period (Months)"], 4.0)

        # Meta_Ads should underperform Google_Search and Organic_Referral on LTV:CAC
        self.assertLess(sc.loc["Meta_Ads", "LTV:CAC"], sc.loc["Google_Search", "LTV:CAC"])
        self.assertGreater(sc.loc["Meta_Ads", "Avg Discount %"], sc.loc["Organic_Referral", "Avg Discount %"])

    def test_cohort_retention_triangle(self) -> None:
        mat = compute_cohort_retention_matrix(self.customers, self.orders)
        self.assertEqual(mat.shape, (12, 12))
        # Month 0 should be 100% across every cohort
        self.assertTrue((mat["M0"] == 100.0).all())
        # Lower-right triangle should be NaN (e.g. 2025-12 at M1)
        self.assertTrue(pd.isna(mat.loc["2025-12", "M1"]))
        self.assertFalse(pd.isna(mat.loc["2025-01", "M11"]))

        curves = compute_retention_curves(self.customers, self.orders, group_col="promo_tier")
        m1 = curves[curves["month_number"] == 1].set_index("promo_tier")["retention_pct"]
        self.assertGreater(m1["No_Promo"], m1["30pct_Off"])

    def test_discount_cannibalization_and_simulator(self) -> None:
        can = compute_discount_cannibalization(self.customers, self.orders).set_index("Promo Tier")
        self.assertLess(can.loc["30pct_Off", "LTV:CAC"], can.loc["No_Promo", "LTV:CAC"])
        self.assertLess(can.loc["30pct_Off", "Month-1 Retention %"], can.loc["No_Promo", "Month-1 Retention %"])

        # Zero-lever simulation should match baseline
        sim_zero = simulate_growth_plan(self.scorecard, budget_shift_pct=0.0, discount_cap_pct=30.0, shipping_savings_per_order=0.0)
        self.assertAlmostEqual(sim_zero["baseline_net_profit"], sim_zero["projected_net_profit"], places=1)

        # Active levers should increase projected Net Profit
        sim_opt = simulate_growth_plan(self.scorecard, budget_shift_pct=30.0, discount_cap_pct=15.0, shipping_savings_per_order=1.50)
        self.assertGreater(sim_opt["projected_net_profit"], sim_opt["baseline_net_profit"])
        self.assertEqual(len(sim_opt["waterfall_steps"]), 5)


if __name__ == "__main__":
    unittest.main()
