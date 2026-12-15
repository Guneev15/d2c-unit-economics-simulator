"""Deterministic synthetic dataset generator for D2C Subscription Box Unit Economics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


COHORT_MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]

CHANNELS = ["Meta_Ads", "Google_Search", "Influencer", "Organic_Referral"]
CHANNEL_WEIGHTS = [0.35, 0.26, 0.22, 0.17]

PROMO_TIERS = ["No_Promo", "15pct_Off", "30pct_Off"]

CHANNEL_PROMO_PROBS = {
    "Meta_Ads": [0.20, 0.35, 0.45],
    "Google_Search": [0.50, 0.35, 0.15],
    "Influencer": [0.20, 0.45, 0.35],
    "Organic_Referral": [0.55, 0.40, 0.05],
}

CHANNEL_BASE_CAC = {
    "Meta_Ads": 66.0,
    "Google_Search": 46.0,
    "Influencer": 56.0,
    "Organic_Referral": 24.0,
}

CHANNEL_RETENTION_OFFSET = {
    "Meta_Ads": -0.05,
    "Google_Search": 0.05,
    "Influencer": -0.02,
    "Organic_Referral": 0.08,
}

CHANNEL_AOV_BOOST = {
    "Meta_Ads": 0.0,
    "Google_Search": 2.5,
    "Influencer": 1.0,
    "Organic_Referral": 3.5,
}

PROMO_DISCOUNT_RATE = {
    "No_Promo": 0.00,
    "15pct_Off": 0.15,
    "30pct_Off": 0.30,
}

# Month 1 drop-off vs Month 2+ steady-state renewal probabilities by promo tier
PROMO_M1_RETENTION = {
    "No_Promo": 0.78,
    "15pct_Off": 0.64,
    "30pct_Off": 0.32,
}

PROMO_STEADY_RETENTION = {
    "No_Promo": 0.89,
    "15pct_Off": 0.82,
    "30pct_Off": 0.68,
}


def generate_d2c_data(
    output_dir: str | Path = "data",
    n_customers: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic D2C customer acquisition and monthly order tables.

    Args:
        output_dir: Directory where ``customers.csv`` and ``monthly_orders.csv`` are saved.
        n_customers: Number of synthetic customers to simulate.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of ``(customers_df, monthly_orders_df)``.
    """
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Cohort weights grow modestly across the year (seasonal Q4 boost)
    cohort_raw_weights = np.array(
        [0.070, 0.072, 0.075, 0.078, 0.080, 0.082, 0.083, 0.085, 0.088, 0.092, 0.097, 0.098]
    )
    cohort_weights = cohort_raw_weights / cohort_raw_weights.sum()

    cohort_indices = rng.choice(len(COHORT_MONTHS), size=n_customers, p=cohort_weights)
    channels = rng.choice(CHANNELS, size=n_customers, p=CHANNEL_WEIGHTS)

    promo_tiers = np.empty(n_customers, dtype=object)
    cacs = np.empty(n_customers, dtype=float)
    base_prices = np.empty(n_customers, dtype=float)

    for ch in CHANNELS:
        mask = channels == ch
        count = int(mask.sum())
        promo_tiers[mask] = rng.choice(PROMO_TIERS, size=count, p=CHANNEL_PROMO_PROBS[ch])
        # Realistic CAC dispersion around channel benchmark
        cacs[mask] = np.round(
            CHANNEL_BASE_CAC[ch] * rng.normal(1.0, 0.08, size=count), 2
        )
        base_prices[mask] = np.clip(
            68.0 + CHANNEL_AOV_BOOST[ch] + rng.normal(0.0, 4.0, size=count),
            56.0,
            90.0,
        )

    cacs = np.clip(cacs, 10.0, 120.0)

    customers_df = pd.DataFrame(
        {
            "customer_id": [f"CUST_{i + 1:05d}" for i in range(n_customers)],
            "cohort_month": [COHORT_MONTHS[idx] for idx in cohort_indices],
            "cohort_index": cohort_indices,
            "channel": channels,
            "promo_tier": promo_tiers,
            "cac": cacs,
        }
    )

    # Simulate Month 0 to Month 11 orders up to observation cutoff (2025-12)
    order_records: list[dict] = []
    max_month_per_cust = 11 - cohort_indices

    # Vectorized survival simulation month-by-month
    active = np.ones(n_customers, dtype=bool)

    for month_num in range(12):
        eligible = max_month_per_cust >= month_num
        if month_num > 0:
            # Compute renewal probability for currently active & eligible customers
            retain_probs = np.zeros(n_customers, dtype=float)
            for ch in CHANNELS:
                ch_mask = channels == ch
                ch_off = CHANNEL_RETENTION_OFFSET[ch]
                for pt in PROMO_TIERS:
                    seg_mask = ch_mask & (promo_tiers == pt)
                    if month_num == 1:
                        base_p = PROMO_M1_RETENTION[pt]
                    else:
                        # Gradual maturity curve: surviving customers retain slightly better over time
                        maturity = min(0.06, 0.015 * (month_num - 2))
                        base_p = PROMO_STEADY_RETENTION[pt] + maturity
                    retain_probs[seg_mask] = np.clip(base_p + ch_off, 0.15, 0.96)

            draws = rng.random(n_customers)
            active = active & eligible & (draws < retain_probs)
        else:
            active = active & eligible

        active_idx = np.flatnonzero(active)
        if active_idx.size == 0:
            continue

        # Order economics for active customers at month_num
        n_act = active_idx.size
        ch_act = channels[active_idx]
        pt_act = promo_tiers[active_idx]
        cohort_act = cohort_indices[active_idx]

        # Slight basket upsell expansion with tenure (+$0.40/month) + noise
        gross_rev = np.round(
            np.clip(
                base_prices[active_idx]
                + 0.40 * month_num
                + rng.normal(0.0, 2.5, size=n_act),
                54.0,
                98.0,
            ),
            2,
        )

        # Acquisition promo applies to Month 0; minimal 3% retention perk on Month 1 for 15pct/30pct?
        # Keep promo strictly on Month 0 so post-promo retention cliff & cannibalization are crystal clear.
        disc_rate = np.zeros(n_act, dtype=float)
        if month_num == 0:
            for pt in PROMO_TIERS:
                disc_rate[pt_act == pt] = PROMO_DISCOUNT_RATE[pt]

        discount_given = np.round(gross_rev * disc_rate, 2)
        net_rev = np.round(gross_rev - discount_given, 2)

        # COGS ~38% of gross value + packaging, shipping ~$9.50 per box
        cogs = np.round(gross_rev * rng.normal(0.38, 0.015, size=n_act), 2)
        shipping_cost = np.round(
            np.clip(rng.normal(9.50, 0.45, size=n_act), 7.80, 11.50), 2
        )
        contribution_margin = np.round(net_rev - cogs - shipping_cost, 2)

        order_months = [COHORT_MONTHS[c + month_num] for c in cohort_act]
        cust_ids = customers_df["customer_id"].to_numpy()[active_idx]

        month_df = pd.DataFrame(
            {
                "order_id": [
                    f"ORD_{cid.split('_')[1]}_M{month_num:02d}" for cid in cust_ids
                ],
                "customer_id": cust_ids,
                "cohort_month": [COHORT_MONTHS[c] for c in cohort_act],
                "order_month": order_months,
                "month_number": month_num,
                "channel": ch_act,
                "promo_tier": pt_act,
                "gross_revenue": gross_rev,
                "discount_given": discount_given,
                "net_revenue": net_rev,
                "cogs": cogs,
                "shipping_cost": shipping_cost,
                "contribution_margin": contribution_margin,
            }
        )
        order_records.append(month_df)

    monthly_orders_df = pd.concat(order_records, ignore_index=True)
    customers_df = customers_df.drop(columns=["cohort_index"])

    customers_df.to_csv(out_path / "customers.csv", index=False)
    monthly_orders_df.to_csv(out_path / "monthly_orders.csv", index=False)

    return customers_df, monthly_orders_df


if __name__ == "__main__":
    cust, ords = generate_d2c_data()
    print(f"Generated {len(cust):,} customers and {len(ords):,} monthly orders.")
