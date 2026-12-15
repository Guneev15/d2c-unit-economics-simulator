"""Analytics engine for D2C unit economics, cohort retention, and profit simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

COHORT_ORDER = [f"2025-{m:02d}" for m in range(1, 13)]


def _cohort_to_index(cohort_series: pd.Series) -> pd.Series:
    """Convert YYYY-MM cohort strings into 0-based month index relative to 2025-01."""
    dt = pd.to_datetime(cohort_series + "-01")
    return (dt.dt.year - 2025) * 12 + (dt.dt.month - 1)


def compute_cohort_retention_matrix(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    max_cohort_idx: int = 11,
) -> pd.DataFrame:
    """Build Monthly Cohort Retention Matrix (% active customers at Month 0..11).

    Unobservable future months in the lower-right triangle are left as ``NaN``.
    """
    if customers_df.empty or orders_df.empty:
        return pd.DataFrame()

    cohort_sizes = (
        customers_df.groupby("cohort_month")["customer_id"]
        .nunique()
        .rename("cohort_size")
    )

    active_counts = (
        orders_df.groupby(["cohort_month", "month_number"])["customer_id"]
        .nunique()
        .unstack(fill_value=np.nan)
    )

    # Ensure columns 0..11 exist in order
    for m in range(12):
        if m not in active_counts.columns:
            active_counts[m] = np.nan
    active_counts = active_counts[list(range(12))]

    # Sort cohorts chronologically
    cohorts_present = sorted(cohort_sizes.index.tolist())
    active_counts = active_counts.reindex(cohorts_present)

    retention_pct = active_counts.div(cohort_sizes.reindex(cohorts_present), axis=0) * 100.0

    # Mask unelapsed months beyond observation horizon (2025-12 -> index 11)
    for cohort_label in cohorts_present:
        c_idx = int(_cohort_to_index(pd.Series([cohort_label])).iloc[0])
        max_m = max_cohort_idx - c_idx
        for m in range(12):
            if m > max_m:
                retention_pct.loc[cohort_label, m] = np.nan

    retention_pct.columns = [f"M{m}" for m in range(12)]
    retention_pct.index.name = "Cohort"
    return retention_pct.round(1)


def compute_retention_curves(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    group_col: str = "channel",
    max_cohort_idx: int = 11,
) -> pd.DataFrame:
    """Compute censoring-adjusted retention curves (%) for Month 0..11 by group."""
    if customers_df.empty or orders_df.empty:
        return pd.DataFrame(columns=[group_col, "month_number", "retention_pct", "eligible_customers"])

    cust = customers_df.copy()
    cust["cohort_idx"] = _cohort_to_index(cust["cohort_month"])
    cust["max_tenure"] = max_cohort_idx - cust["cohort_idx"]

    rows = []
    groups = sorted(cust[group_col].unique().tolist())
    for grp in groups:
        grp_cust = cust[cust[group_col] == grp]
        grp_ords = orders_df[orders_df[group_col] == grp]
        for m in range(12):
            eligible_n = int((grp_cust["max_tenure"] >= m).sum())
            if eligible_n == 0:
                continue
            active_n = int(
                grp_ords.loc[grp_ords["month_number"] == m, "customer_id"].nunique()
            )
            rows.append(
                {
                    group_col: grp,
                    "month_number": m,
                    "active_customers": active_n,
                    "eligible_customers": eligible_n,
                    "retention_pct": round(100.0 * active_n / eligible_n, 2),
                }
            )

    return pd.DataFrame(rows)


def _compute_group_12m_ltv_and_payback(
    cust_group: pd.DataFrame,
    ords_group: pd.DataFrame,
    cac: float,
    max_cohort_idx: int = 11,
) -> tuple[float, float]:
    """Compute censoring-adjusted 12M Contribution Margin LTV and Payback (Months)."""
    cust = cust_group.copy()
    cust["cohort_idx"] = _cohort_to_index(cust["cohort_month"])
    cust["max_tenure"] = max_cohort_idx - cust["cohort_idx"]

    monthly_cm_per_acq = []
    for m in range(12):
        eligible_n = int((cust["max_tenure"] >= m).sum())
        if eligible_n == 0:
            monthly_cm_per_acq.append(0.0)
            continue
        cm_m = float(ords_group.loc[ords_group["month_number"] == m, "contribution_margin"].sum())
        monthly_cm_per_acq.append(cm_m / eligible_n)

    ltv_12m = float(sum(monthly_cm_per_acq))

    # Linear interpolation for Payback Period (Months)
    # Month 0 corresponds to [0, 1] months post-acquisition; Month m completes at m + 1 months.
    cum_cm = np.cumsum(monthly_cm_per_acq)
    if cum_cm[0] >= cac:
        payback = round(max(0.1, cac / max(cum_cm[0], 1e-6)), 2)
    else:
        payback = np.nan
        for m in range(1, 12):
            if cum_cm[m] >= cac:
                prev_cm = cum_cm[m - 1]
                inc_cm = cum_cm[m] - prev_cm
                frac = (cac - prev_cm) / max(inc_cm, 1e-6)
                payback = round(float(m) + frac, 2)
                break
        if np.isnan(payback):
            # Extrapolate beyond Month 11 if not yet paid back within 12 months
            avg_tail = max(float(np.mean(monthly_cm_per_acq[-3:])), 0.5)
            remaining = max(cac - cum_cm[-1], 0.0)
            payback = round(12.0 + remaining / avg_tail, 2)

    return round(ltv_12m, 2), float(payback)


def compute_channel_scorecard(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    max_cohort_idx: int = 11,
) -> pd.DataFrame:
    """Compute Channel Unit Economics Scorecard.

    Columns include Customers, CAC, 12M LTV (Contribution Margin), LTV:CAC,
    Payback Period (Months), Avg Discount %, plus totals for simulation.
    """
    if customers_df.empty or orders_df.empty:
        return pd.DataFrame()

    rows = []
    for channel, cust_grp in customers_df.groupby("channel"):
        ords_grp = orders_df[orders_df["channel"] == channel]
        n_cust = int(cust_grp["customer_id"].nunique())
        acq_spend = float(cust_grp["cac"].sum())
        cac = acq_spend / n_cust

        ltv_12m, payback = _compute_group_12m_ltv_and_payback(
            cust_grp, ords_grp, cac=cac, max_cohort_idx=max_cohort_idx
        )
        ltv_cac = ltv_12m / cac if cac > 0 else 0.0

        total_orders = int(len(ords_grp))
        gross_rev = float(ords_grp["gross_revenue"].sum())
        discount_given = float(ords_grp["discount_given"].sum())
        net_rev = float(ords_grp["net_revenue"].sum())
        cogs = float(ords_grp["cogs"].sum())
        shipping_cost = float(ords_grp["shipping_cost"].sum())
        total_cm = float(ords_grp["contribution_margin"].sum())
        avg_discount_pct = (discount_given / gross_rev * 100.0) if gross_rev > 0 else 0.0

        m0_ords = ords_grp[ords_grp["month_number"] == 0]
        m0_disc_pct = (
            float(m0_ords["discount_given"].sum()) / max(float(m0_ords["gross_revenue"].sum()), 1e-6) * 100.0
        )

        # Censoring-adjusted 12M projected orders per customer
        cust_tmp = cust_grp.copy()
        cust_tmp["max_tenure"] = max_cohort_idx - _cohort_to_index(cust_tmp["cohort_month"])
        exp_orders_per_cust = sum(
            len(ords_grp[ords_grp["month_number"] == m]) / max(int((cust_tmp["max_tenure"] >= m).sum()), 1)
            for m in range(12)
        )

        rows.append(
            {
                "Channel": channel,
                "Customers": n_cust,
                "CAC": round(cac, 2),
                "12M LTV (Contribution Margin)": round(ltv_12m, 2),
                "LTV:CAC": round(ltv_cac, 2),
                "Payback Period (Months)": round(payback, 2),
                "Avg Discount %": round(avg_discount_pct, 2),
                "Month-0 Discount %": round(m0_disc_pct, 2),
                "Orders": total_orders,
                "12M Orders / Cust": round(exp_orders_per_cust, 2),
                "Gross Revenue": round(gross_rev, 2),
                "Discount Given": round(discount_given, 2),
                "Net Revenue": round(net_rev, 2),
                "COGS": round(cogs, 2),
                "Shipping Cost": round(shipping_cost, 2),
                "Contribution Margin": round(total_cm, 2),
                "Acquisition Spend": round(acq_spend, 2),
                "Observed Net Profit": round(total_cm - acq_spend, 2),
            }
        )

    df = pd.DataFrame(rows).sort_values("LTV:CAC", ascending=False).reset_index(drop=True)
    return df


def compute_discount_cannibalization(
    customers_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    max_cohort_idx: int = 11,
) -> pd.DataFrame:
    """Compare Gross (Vanity) Revenue vs Net Contribution Margin across promo tiers."""
    if customers_df.empty or orders_df.empty:
        return pd.DataFrame()

    tier_order = ["No_Promo", "15pct_Off", "30pct_Off"]
    rows = []
    for tier in tier_order:
        cust_grp = customers_df[customers_df["promo_tier"] == tier]
        if cust_grp.empty:
            continue
        ords_grp = orders_df[orders_df["promo_tier"] == tier]

        n_cust = int(cust_grp["customer_id"].nunique())
        cac = float(cust_grp["cac"].mean())
        acq_spend = float(cust_grp["cac"].sum())

        ltv_12m, payback = _compute_group_12m_ltv_and_payback(
            cust_grp, ords_grp, cac=cac, max_cohort_idx=max_cohort_idx
        )

        m0_ords = ords_grp[ords_grp["month_number"] == 0]
        m0_gross = float(m0_ords["gross_revenue"].sum())
        m0_cm = float(m0_ords["contribution_margin"].sum())

        gross_rev = float(ords_grp["gross_revenue"].sum())
        discount_given = float(ords_grp["discount_given"].sum())
        net_rev = float(ords_grp["net_revenue"].sum())
        total_cm = float(ords_grp["contribution_margin"].sum())
        cm_margin_pct = (total_cm / gross_rev * 100.0) if gross_rev > 0 else 0.0

        # Month-1 retention (censoring-adjusted)
        cust_tmp = cust_grp.copy()
        cust_tmp["max_tenure"] = max_cohort_idx - _cohort_to_index(cust_tmp["cohort_month"])
        elig_m1 = int((cust_tmp["max_tenure"] >= 1).sum())
        act_m1 = int(ords_grp.loc[ords_grp["month_number"] == 1, "customer_id"].nunique())
        m1_ret = (100.0 * act_m1 / elig_m1) if elig_m1 > 0 else 0.0

        rows.append(
            {
                "Promo Tier": tier,
                "Customers": n_cust,
                "Month-0 Gross Revenue": round(m0_gross, 2),
                "Month-0 Contribution Margin": round(m0_cm, 2),
                "Month-1 Retention %": round(m1_ret, 1),
                "Total Gross Revenue": round(gross_rev, 2),
                "Total Discount Given": round(discount_given, 2),
                "Total Net Revenue": round(net_rev, 2),
                "Total Contribution Margin": round(total_cm, 2),
                "CM % of Gross Revenue": round(cm_margin_pct, 1),
                "12M LTV": round(ltv_12m, 2),
                "Avg CAC": round(cac, 2),
                "LTV:CAC": round(ltv_12m / cac if cac > 0 else 0.0, 2),
                "Payback (Months)": round(payback, 2),
                "Observed Net Profit": round(total_cm - acq_spend, 2),
            }
        )

    return pd.DataFrame(rows)


def simulate_growth_plan(
    channel_df: pd.DataFrame,
    budget_shift_pct: float = 25.0,
    discount_cap_pct: float = 15.0,
    shipping_savings_per_order: float = 1.25,
) -> dict:
    """Simulate Net Profit impact of reallocating budget, capping discounts, and cutting shipping.

    Args:
        channel_df: Output from ``compute_channel_scorecard``.
        budget_shift_pct: % of spend shifted from channels with LTV:CAC < 3.0 to >= 3.0.
        discount_cap_pct: Maximum allowed Month-0 discount % (10..30). Lower caps reclaim margin
            on over-discounted channels while accounting for realistic Month-0 volume elasticity.
        shipping_savings_per_order: Fulfillment/carrier savings per box ($).

    Returns:
        Dictionary with Baseline vs. Projected metrics, waterfall breakdown, and channel projections.
    """
    if channel_df.empty:
        return {
            "baseline_gross_revenue": 0.0,
            "baseline_net_profit": 0.0,
            "projected_gross_revenue": 0.0,
            "projected_net_profit": 0.0,
            "net_profit_delta": 0.0,
            "net_profit_lift_pct": 0.0,
            "waterfall_steps": [],
            "channel_projection_df": pd.DataFrame(),
        }

    df = channel_df.copy()

    # Baseline observed totals
    base_gross = float(df["Gross Revenue"].sum())
    base_disc = float(df["Discount Given"].sum())
    base_net_rev = float(df["Net Revenue"].sum())
    base_cogs = float(df["COGS"].sum())
    base_ship = float(df["Shipping Cost"].sum())
    base_cm = float(df["Contribution Margin"].sum())
    base_spend = float(df["Acquisition Spend"].sum())
    base_profit = base_cm - base_spend

    # Identify donor (LTV:CAC < 3.0) and recipient (LTV:CAC >= 3.0) channels
    donors = df["LTV:CAC"] < 3.0
    recipients = df["LTV:CAC"] >= 3.0

    shift_frac = float(np.clip(budget_shift_pct, 0.0, 80.0)) / 100.0
    shifted_spend_pool = float(df.loc[donors, "Acquisition Spend"].sum()) * shift_frac

    # If all or no channels meet criteria, gracefully skip shift
    if not donors.any() or not recipients.any():
        shifted_spend_pool = 0.0

    rec_total_spend = float(df.loc[recipients, "Acquisition Spend"].sum())

    # 1. Budget Reallocation Effect (keeping baseline discount & shipping per unit)
    proj_spend = df["Acquisition Spend"].to_numpy(dtype=float).copy()
    proj_cust = df["Customers"].to_numpy(dtype=float).copy()
    cm_per_cust = (df["Contribution Margin"] / df["Customers"]).to_numpy(dtype=float)
    gross_per_cust = (df["Gross Revenue"] / df["Customers"]).to_numpy(dtype=float)
    disc_per_cust = (df["Discount Given"] / df["Customers"]).to_numpy(dtype=float)
    orders_per_cust = (df["Orders"] / df["Customers"]).to_numpy(dtype=float)
    ship_per_order = (df["Shipping Cost"] / df["Orders"]).to_numpy(dtype=float)
    cogs_per_order = (df["COGS"] / df["Orders"]).to_numpy(dtype=float)

    for idx in range(len(df)):
        if donors.iloc[idx] and shifted_spend_pool > 0:
            delta_spend = -proj_spend[idx] * shift_frac
            proj_spend[idx] += delta_spend
            proj_cust[idx] *= 1.0 - shift_frac
        elif recipients.iloc[idx] and shifted_spend_pool > 0:
            share = proj_spend[idx] / max(rec_total_spend, 1e-6)
            added_spend = shifted_spend_pool * share
            proj_spend[idx] += added_spend
            # Realistic diminishing returns: marginal CAC rises mildly with spend expansion
            eff_cac = float(df["CAC"].iloc[idx]) * (1.0 + 0.18 * shift_frac)
            proj_cust[idx] += added_spend / max(eff_cac, 1.0)

    cm_after_shift = float(np.sum(proj_cust * cm_per_cust))
    profit_after_shift = cm_after_shift - float(np.sum(proj_spend))
    budget_shift_delta = profit_after_shift - base_profit

    # 2. Discount Cap Effect (capping Month-0 promo rate reduces wasted discount & improves quality)
    cap_pct = float(np.clip(discount_cap_pct, 5.0, 30.0))
    m0_disc_arr = df["Month-0 Discount %"].to_numpy(dtype=float)
    excess_disc_pct = np.maximum(0.0, m0_disc_arr - cap_pct)
    # Excess fraction of Month-0 discount trimmed; modest top-of-funnel volume loss (0.20 * excess/100)
    # more than offset by margin recovery + higher repeat retention quality (+0.35 * excess/100 on repeat orders)
    trim_ratio = np.where(m0_disc_arr > 0, excess_disc_pct / m0_disc_arr, 0.0)

    proj_gross = proj_cust * gross_per_cust
    proj_orders = proj_cust * orders_per_cust
    proj_disc = proj_cust * disc_per_cust

    # Mild volume adjustment from removing steep bargain-hunter promos, offset by quality retention
    vol_factor = 1.0 - 0.12 * (excess_disc_pct / 100.0) + 0.20 * (excess_disc_pct / 100.0)
    proj_orders_post_cap = proj_orders * vol_factor
    proj_gross_post_cap = proj_gross * vol_factor
    # Discount drops sharply by trim_ratio on Month-0 portion
    proj_disc_post_cap = proj_disc * (1.0 - 0.85 * trim_ratio)

    proj_cogs_post_cap = proj_orders_post_cap * cogs_per_order
    proj_ship_pre_sav = proj_orders_post_cap * ship_per_order

    cm_after_disc_cap = float(
        np.sum(proj_gross_post_cap - proj_disc_post_cap - proj_cogs_post_cap - proj_ship_pre_sav)
    )
    discount_cap_delta = cm_after_disc_cap - cm_after_shift

    # 3. Shipping Savings per Order
    ship_sav = float(np.clip(shipping_savings_per_order, 0.0, 5.0))
    shipping_savings_delta = float(np.sum(proj_orders_post_cap) * ship_sav)

    proj_ship_final = np.maximum(0.0, proj_ship_pre_sav - proj_orders_post_cap * ship_sav)
    proj_cm_final = proj_gross_post_cap - proj_disc_post_cap - proj_cogs_post_cap - proj_ship_final
    proj_profit_arr = proj_cm_final - proj_spend

    proj_total_gross = float(np.sum(proj_gross_post_cap))
    proj_total_net_rev = float(np.sum(proj_gross_post_cap - proj_disc_post_cap))
    proj_total_cm = float(np.sum(proj_cm_final))
    proj_total_spend = float(np.sum(proj_spend))
    proj_total_profit = float(np.sum(proj_profit_arr))

    net_profit_delta = proj_total_profit - base_profit
    lift_pct = (net_profit_delta / abs(base_profit) * 100.0) if abs(base_profit) > 1e-6 else 0.0

    channel_proj_df = pd.DataFrame(
        {
            "Channel": df["Channel"],
            "Baseline Customers": df["Customers"],
            "Projected Customers": np.round(proj_cust, 0).astype(int),
            "Baseline Spend": np.round(df["Acquisition Spend"], 2),
            "Projected Spend": np.round(proj_spend, 2),
            "Baseline Net Profit": np.round(df["Observed Net Profit"], 2),
            "Projected Net Profit": np.round(proj_profit_arr, 2),
            "Net Profit Delta": np.round(proj_profit_arr - df["Observed Net Profit"].to_numpy(), 2),
        }
    )

    waterfall_steps = [
        {"Step": "Baseline Net Profit", "Amount": round(base_profit, 2), "Type": "base"},
        {"Step": "Budget Reallocation", "Amount": round(budget_shift_delta, 2), "Type": "delta"},
        {"Step": "Discount Cap Recovery", "Amount": round(discount_cap_delta, 2), "Type": "delta"},
        {"Step": "Shipping Optimization", "Amount": round(shipping_savings_delta, 2), "Type": "delta"},
        {"Step": "Projected Net Profit", "Amount": round(proj_total_profit, 2), "Type": "total"},
    ]

    return {
        "baseline_gross_revenue": round(base_gross, 2),
        "baseline_discount_given": round(base_disc, 2),
        "baseline_net_revenue": round(base_net_rev, 2),
        "baseline_cogs": round(base_cogs, 2),
        "baseline_shipping_cost": round(base_ship, 2),
        "baseline_contribution_margin": round(base_cm, 2),
        "baseline_acq_spend": round(base_spend, 2),
        "baseline_net_profit": round(base_profit, 2),
        "projected_gross_revenue": round(proj_total_gross, 2),
        "projected_net_revenue": round(proj_total_net_rev, 2),
        "projected_contribution_margin": round(proj_total_cm, 2),
        "projected_acq_spend": round(proj_total_spend, 2),
        "projected_net_profit": round(proj_total_profit, 2),
        "net_profit_delta": round(net_profit_delta, 2),
        "net_profit_lift_pct": round(lift_pct, 2),
        "budget_shift_delta": round(budget_shift_delta, 2),
        "discount_cap_delta": round(discount_cap_delta, 2),
        "shipping_savings_delta": round(shipping_savings_delta, 2),
        "waterfall_steps": waterfall_steps,
        "channel_projection_df": channel_proj_df,
    }
