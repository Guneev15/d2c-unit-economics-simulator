"""Streamlit CFO & Growth Cockpit for D2C Subscription Box Unit Economics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    compute_channel_scorecard,
    compute_cohort_retention_matrix,
    compute_discount_cannibalization,
    compute_retention_curves,
    simulate_growth_plan,
)
from src.data_generator import generate_d2c_data

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(
    page_title="D2C Unit Economics & Retention Cockpit",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive card styling matching .streamlit/config.toml dark slate palette
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 14px 18px;
    }
    .guide-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .guide-card h4 { margin: 0 0 6px 0; color: #38BDF8; font-size: 1.05rem; }
    .guide-card p { margin: 0; color: #E2E8F0; line-height: 1.5; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    cust_path = DATA_DIR / "customers.csv"
    ords_path = DATA_DIR / "monthly_orders.csv"
    if not cust_path.exists() or not ords_path.exists():
        return generate_d2c_data(output_dir=DATA_DIR)
    return pd.read_csv(cust_path), pd.read_csv(ords_path)


customers_df, orders_df = load_data()

# Sidebar Filters
st.sidebar.title("Cockpit Filters")
all_channels = sorted(customers_df["channel"].unique().tolist())
all_promos = ["No_Promo", "15pct_Off", "30pct_Off"]
available_promos = [p for p in all_promos if p in customers_df["promo_tier"].unique()]

selected_channels = st.sidebar.multiselect(
    "Acquisition Channel",
    options=all_channels,
    default=all_channels,
)
selected_promos = st.sidebar.multiselect(
    "Promo Tier",
    options=available_promos,
    default=available_promos,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Dataset: 10,000 D2C box subscribers across 12 cohorts (2025-01 to 2025-12), "
    "tracked Month 0 to Month 11."
)

if not selected_channels or not selected_promos:
    st.warning("Select at least one Acquisition Channel and one Promo Tier in the sidebar.")
    st.stop()

cust_f = customers_df[
    customers_df["channel"].isin(selected_channels)
    & customers_df["promo_tier"].isin(selected_promos)
].copy()
ords_f = orders_df[
    orders_df["channel"].isin(selected_channels)
    & orders_df["promo_tier"].isin(selected_promos)
].copy()

if cust_f.empty or ords_f.empty:
    st.warning("No customer records match the current filter combination.")
    st.stop()

scorecard_df = compute_channel_scorecard(cust_f, ords_f)
cannibal_df = compute_discount_cannibalization(cust_f, ords_f)
retention_matrix = compute_cohort_retention_matrix(cust_f, ords_f)

# Header & Top KPIs
st.title("D2C Subscription Box Unit Economics & Retention Cockpit")
st.caption(
    "CFO & Growth Analytics — Separating profitable organic/search acquisition from "
    "discount-cannibalized vanity revenue."
)

total_customers = int(len(cust_f))
total_spend = float(cust_f["cac"].sum())
blended_cac = total_spend / max(total_customers, 1)
weighted_ltv = float(
    (scorecard_df["12M LTV (Contribution Margin)"] * scorecard_df["Customers"]).sum()
    / max(scorecard_df["Customers"].sum(), 1)
)
blended_ltv_cac = weighted_ltv / max(blended_cac, 1e-6)
weighted_payback = float(
    (scorecard_df["Payback Period (Months)"] * scorecard_df["Customers"]).sum()
    / max(scorecard_df["Customers"].sum(), 1)
)
observed_net_profit = float(ords_f["contribution_margin"].sum() - total_spend)
total_discount_given = float(ords_f["discount_given"].sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Acquired Customers", f"{total_customers:,}")
k2.metric("Blended 12M LTV:CAC", f"{blended_ltv_cac:.2f}x", delta="Target >= 3.0x")
k3.metric("Blended CAC Payback", f"{weighted_payback:.1f} mo", delta="Target < 4.0 mo")
k4.metric("Observed Net Profit", f"${observed_net_profit:,.0f}")
k5.metric("Discounts Given Away", f"${total_discount_given:,.0f}")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Channel Unit Economics & LTV:CAC",
        "Cohort Retention Triangle",
        "Discount Cannibalization & Profit Simulator",
        "Plain-English BA Guide",
    ]
)

# ------------------------------------------------------------------
# TAB 1: Channel Unit Economics & LTV:CAC
# ------------------------------------------------------------------
with tab1:
    c_left, c_right = st.columns(2)

    with c_left:
        fig_ltv = px.bar(
            scorecard_df,
            x="Channel",
            y="LTV:CAC",
            color="LTV:CAC",
            color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
            text=scorecard_df["LTV:CAC"].map(lambda v: f"{v:.2f}x"),
            title="12-Month LTV:CAC Ratio by Channel",
        )
        fig_ltv.add_hline(
            y=3.0,
            line_dash="dash",
            line_color="#38BDF8",
            annotation_text="3.0x Healthy SaaS/D2C Benchmark",
            annotation_position="top right",
        )
        fig_ltv.update_traces(textposition="outside")
        fig_ltv.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            coloraxis_showscale=False,
            yaxis_title="LTV : CAC Multiple",
            margin=dict(t=50, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_ltv, use_container_width=True)

    with c_right:
        fig_pb = px.bar(
            scorecard_df,
            x="Channel",
            y="Payback Period (Months)",
            color="Payback Period (Months)",
            color_continuous_scale=["#10B981", "#F59E0B", "#F43F5E"],
            text=scorecard_df["Payback Period (Months)"].map(lambda v: f"{v:.1f} mo"),
            title="CAC Payback Period (Months) by Channel",
        )
        fig_pb.add_hline(
            y=4.0,
            line_dash="dash",
            line_color="#38BDF8",
            annotation_text="4.0-Month Working-Capital Cap",
            annotation_position="top right",
        )
        fig_pb.update_traces(textposition="outside")
        fig_pb.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            coloraxis_showscale=False,
            yaxis_title="Months to Recover CAC",
            margin=dict(t=50, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_pb, use_container_width=True)

    st.subheader("Channel Unit Economics Scorecard")
    display_cols = [
        "Channel",
        "Customers",
        "CAC",
        "12M LTV (Contribution Margin)",
        "LTV:CAC",
        "Payback Period (Months)",
        "Avg Discount %",
        "12M Orders / Cust",
        "Gross Revenue",
        "Contribution Margin",
        "Observed Net Profit",
    ]
    st.dataframe(
        scorecard_df[display_cols].style.format(
            {
                "Customers": "{:,}",
                "CAC": "${:,.2f}",
                "12M LTV (Contribution Margin)": "${:,.2f}",
                "LTV:CAC": "{:.2f}x",
                "Payback Period (Months)": "{:.2f}",
                "Avg Discount %": "{:.1f}%",
                "12M Orders / Cust": "{:.2f}",
                "Gross Revenue": "${:,.0f}",
                "Contribution Margin": "${:,.0f}",
                "Observed Net Profit": "${:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ------------------------------------------------------------------
# TAB 2: Cohort Retention Triangle
# ------------------------------------------------------------------
with tab2:
    st.subheader("Monthly Cohort Retention Triangle (% Active Subscribers)")
    z_vals = retention_matrix.to_numpy(dtype=float)
    text_vals = np.where(
        np.isnan(z_vals),
        "",
        np.vectorize(lambda x: f"{x:.0f}%" if not np.isnan(x) else "")(z_vals),
    )

    fig_heat = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=retention_matrix.columns.tolist(),
            y=retention_matrix.index.tolist(),
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale="Blues",
            zmin=0,
            zmax=100,
            hoverongaps=False,
            colorbar=dict(title="Retention %"),
        )
    )
    fig_heat.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        yaxis=dict(autorange="reversed", title="Acquisition Cohort"),
        xaxis=dict(title="Subscription Month (M0 = Acquisition)"),
        height=440,
        margin=dict(t=30, b=40, l=20, r=20),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    r_left, r_right = st.columns(2)
    with r_left:
        ch_curves = compute_retention_curves(cust_f, ords_f, group_col="channel")
        fig_ch_curve = px.line(
            ch_curves,
            x="month_number",
            y="retention_pct",
            color="channel",
            markers=True,
            title="Retention Curve by Acquisition Channel",
            labels={
                "month_number": "Month Number",
                "retention_pct": "Active Retention (%)",
                "channel": "Channel",
            },
        )
        fig_ch_curve.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            yaxis=dict(range=[0, 105]),
        )
        st.plotly_chart(fig_ch_curve, use_container_width=True)

    with r_right:
        pt_curves = compute_retention_curves(cust_f, ords_f, group_col="promo_tier")
        fig_pt_curve = px.line(
            pt_curves,
            x="month_number",
            y="retention_pct",
            color="promo_tier",
            markers=True,
            title="Retention Curve by Promo Tier (The Month-1 Promo Cliff)",
            labels={
                "month_number": "Month Number",
                "retention_pct": "Active Retention (%)",
                "promo_tier": "Promo Tier",
            },
            color_discrete_map={
                "No_Promo": "#10B981",
                "15pct_Off": "#38BDF8",
                "30pct_Off": "#F43F5E",
            },
        )
        fig_pt_curve.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            yaxis=dict(range=[0, 105]),
        )
        st.plotly_chart(fig_pt_curve, use_container_width=True)

# ------------------------------------------------------------------
# TAB 3: Discount Cannibalization & Profit Simulator
# ------------------------------------------------------------------
with tab3:
    st.subheader("Discount Cannibalization: Vanity Gross Revenue vs. Contribution Margin")
    if not cannibal_df.empty:
        can_long = cannibal_df.melt(
            id_vars=["Promo Tier"],
            value_vars=["Month-0 Gross Revenue", "Month-0 Contribution Margin", "Total Contribution Margin"],
            var_name="Metric",
            value_name="Dollars",
        )
        fig_can = px.bar(
            can_long,
            x="Promo Tier",
            y="Dollars",
            color="Metric",
            barmode="group",
            title="Why 30% Off Looks Good on Top-Line Revenue but Destroys Net Margin",
            color_discrete_sequence=["#64748B", "#38BDF8", "#10B981"],
        )
        fig_can.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            yaxis_title="USD ($)",
        )
        st.plotly_chart(fig_can, use_container_width=True)

        st.dataframe(
            cannibal_df[
                [
                    "Promo Tier",
                    "Customers",
                    "Month-0 Gross Revenue",
                    "Month-0 Contribution Margin",
                    "Month-1 Retention %",
                    "12M LTV",
                    "LTV:CAC",
                    "Payback (Months)",
                    "Observed Net Profit",
                ]
            ].style.format(
                {
                    "Customers": "{:,}",
                    "Month-0 Gross Revenue": "${:,.0f}",
                    "Month-0 Contribution Margin": "${:,.0f}",
                    "Month-1 Retention %": "{:.1f}%",
                    "12M LTV": "${:,.2f}",
                    "LTV:CAC": "{:.2f}x",
                    "Payback (Months)": "{:.2f}",
                    "Observed Net Profit": "${:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("Interactive CFO Growth & Margin Simulator")
    s1, s2, s3 = st.columns(3)
    budget_shift = s1.slider(
        "Shift Budget from <3.0x LTV:CAC Channels (%)",
        min_value=0,
        max_value=60,
        value=30,
        step=5,
    )
    discount_cap = s2.slider(
        "Cap Max Month-0 Promo Discount (%)",
        min_value=10,
        max_value=30,
        value=15,
        step=1,
    )
    ship_savings = s3.slider(
        "Shipping Savings per Order ($)",
        min_value=0.0,
        max_value=3.0,
        value=1.25,
        step=0.25,
    )

    sim = simulate_growth_plan(
        scorecard_df,
        budget_shift_pct=budget_shift,
        discount_cap_pct=discount_cap,
        shipping_savings_per_order=ship_savings,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline Net Profit", f"${sim['baseline_net_profit']:,.0f}")
    m2.metric(
        "Projected Net Profit",
        f"${sim['projected_net_profit']:,.0f}",
        delta=f"+${sim['net_profit_delta']:,.0f} ({sim['net_profit_lift_pct']:+.1f}%)",
    )
    m3.metric("Baseline Gross (Vanity) Rev", f"${sim['baseline_gross_revenue']:,.0f}")
    m4.metric("Projected Gross Revenue", f"${sim['projected_gross_revenue']:,.0f}")

    w_left, w_right = st.columns([3, 2])
    with w_left:
        steps = sim["waterfall_steps"]
        fig_wf = go.Figure(
            go.Waterfall(
                name="Profit Bridge",
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=[s["Step"] for s in steps],
                y=[s["Amount"] for s in steps],
                text=[f"${s['Amount']:+,.0f}" if s["Type"] == "delta" else f"${s['Amount']:,.0f}" for s in steps],
                textposition="outside",
                increasing={"marker": {"color": "#10B981"}},
                decreasing={"marker": {"color": "#F43F5E"}},
                totals={"marker": {"color": "#38BDF8"}},
            )
        )
        fig_wf.update_layout(
            title="Net Profit Bridge: Baseline to Optimized Growth Plan",
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            yaxis_title="USD ($)",
            showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with w_right:
        comp_df = pd.DataFrame(
            {
                "Scenario": ["Baseline", "Baseline", "Optimized Plan", "Optimized Plan"],
                "Metric": ["Vanity Gross Revenue", "Net Profit", "Vanity Gross Revenue", "Net Profit"],
                "USD": [
                    sim["baseline_gross_revenue"],
                    sim["baseline_net_profit"],
                    sim["projected_gross_revenue"],
                    sim["projected_net_profit"],
                ],
            }
        )
        fig_comp = px.bar(
            comp_df,
            x="Scenario",
            y="USD",
            color="Metric",
            barmode="group",
            title="Vanity Revenue vs. True Net Profit",
            color_discrete_map={
                "Vanity Gross Revenue": "#64748B",
                "Net Profit": "#10B981",
            },
        )
        fig_comp.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            yaxis_title="USD ($)",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

# ------------------------------------------------------------------
# TAB 4: Plain-English BA Guide
# ------------------------------------------------------------------
with tab4:
    st.subheader("Plain-English Business Analytics Glossary")
    guides = [
        (
            "Lifetime Value (12M LTV — Contribution Margin)",
            "LTV measures the total net profit dollars an average customer generates after product cost (COGS), discounts, and shipping over their first 12 months. Measuring LTV on contribution margin—rather than gross revenue—prevents overvaluing high-volume, low-margin shoppers.",
        ),
        (
            "Customer Acquisition Cost (CAC)",
            "CAC is the total sales and marketing spend required to win one paying subscriber, calculated as channel ad spend divided by newly acquired customers. Lowering CAC or shifting spend to higher-intent channels directly improves capital efficiency.",
        ),
        (
            "CAC Payback Period (Months)",
            "Payback Period tells you how many months it takes for a customer's cumulative contribution margin to repay their upfront acquisition cost. In D2C subscriptions, a payback under 4 months keeps cash flow healthy and reduces financing risk.",
        ),
        (
            "Contribution Margin (CM)",
            "Contribution Margin is the money left over from each box after subtracting discounts, product COGS, and shipping costs—before marketing overhead. It represents the true cash generated per order to pay back CAC and fund fixed company costs.",
        ),
        (
            "Discount Cannibalization",
            "Discount cannibalization occurs when steep promotions (like 30% off) inflate short-term gross revenue while attracting bargain hunters who churn immediately at Month 1. Instead of growing profit, deep discounts eat into margin and train customers to wait for deals.",
        ),
    ]
    for title, body in guides:
        st.markdown(
            f'<div class="guide-card"><h4>{title}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )
