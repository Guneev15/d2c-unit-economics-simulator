"""D2C Unit Economics & Retention — Streamlit Analytics Application."""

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
    page_title="D2C Unit Economics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF;
        color: #111827;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }
    .app-header {
        margin-bottom: 1.25rem;
    }
    .app-header h1 {
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #111827;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
    }
    .app-header p {
        font-size: 0.925rem;
        color: #6B7280;
        margin: 0;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 14px 16px;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.78rem;
        font-weight: 500;
        color: #6B7280;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 600;
        color: #111827;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.78rem;
        font-variant-numeric: tabular-nums;
    }
    /* Crisp underline-tab navigation via horizontal st.radio */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        gap: 1.5rem;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0;
        margin-top: 0.5rem;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        padding: 0.55rem 0.15rem !important;
        margin: 0 !important;
        cursor: pointer;
        transition: color 0.15s ease, border-color 0.15s ease;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label p {
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #6B7280 !important;
        margin: 0 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:hover p {
        color: #111827 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        border-bottom: 2px solid #2563EB !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #2563EB !important;
        font-weight: 600 !important;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #111827;
        margin: 0.5rem 0 0.75rem 0;
        letter-spacing: -0.01em;
    }
    .note-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .note-card h4 {
        margin: 0 0 6px 0;
        color: #111827;
        font-size: 0.98rem;
        font-weight: 600;
    }
    .note-card p {
        margin: 0;
        color: #4B5563;
        line-height: 1.55;
        font-size: 0.9rem;
    }
    hr.hairline {
        border: none;
        border-top: 1px solid #E5E7EB;
        margin: 1.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig: go.Figure, title: str, yaxis_title: str = "", height: int = 360) -> go.Figure:
    """Apply restrained light-minimalist styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#111827"), x=0, xanchor="left"),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111827", family="sans-serif", size=12),
        xaxis=dict(
            showgrid=False,
            linecolor="#E5E7EB",
            tickfont=dict(color="#6B7280"),
            title_font=dict(color="#4B5563"),
        ),
        yaxis=dict(
            gridcolor="#F3F4F6",
            zerolinecolor="#E5E7EB",
            tickfont=dict(color="#6B7280"),
            title_font=dict(color="#4B5563"),
            title=yaxis_title,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#4B5563"),
            title_text="",
        ),
        height=height,
        margin=dict(t=52, b=32, l=16, r=16),
    )
    return fig


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    cust_path = DATA_DIR / "customers.csv"
    ords_path = DATA_DIR / "monthly_orders.csv"
    if not cust_path.exists() or not ords_path.exists():
        return generate_d2c_data(output_dir=DATA_DIR)
    return pd.read_csv(cust_path), pd.read_csv(ords_path)


customers_df, orders_df = load_data()

# Sidebar Filters
st.sidebar.markdown("### Filters")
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
    "10,000 D2C subscribers across 12 monthly cohorts (2025-01 to 2025-12), "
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

# Header
st.markdown(
    """
    <div class="app-header">
        <h1>D2C Unit Economics &amp; Retention</h1>
        <p>Channel contribution margin, cohort retention decay, and promotional discount impact across 10,000 subscribers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Row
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
k2.metric("Blended 12M LTV:CAC", f"{blended_ltv_cac:.2f}x", delta="Target >= 3.0x", delta_color="off")
k3.metric("Blended CAC Payback", f"{weighted_payback:.1f} mo", delta="Target < 4.0 mo", delta_color="off")
k4.metric("Observed Net Profit", f"${observed_net_profit:,.0f}")
k5.metric("Discounts Given", f"${total_discount_given:,.0f}")

# Top Horizontal Navigation
VIEWS = ["Unit Economics", "Cohorts", "Profit Simulator", "Notes"]
active_view = st.radio(
    "Navigation",
    options=VIEWS,
    horizontal=True,
    label_visibility="collapsed",
)

# ------------------------------------------------------------------
# VIEW 1: Unit Economics
# ------------------------------------------------------------------
if active_view == "Unit Economics":
    c_left, c_right = st.columns(2)

    with c_left:
        ltv_colors = ["#2563EB" if v >= 3.0 else "#94A3B8" for v in scorecard_df["LTV:CAC"]]
        fig_ltv = go.Figure(
            go.Bar(
                x=scorecard_df["Channel"],
                y=scorecard_df["LTV:CAC"],
                marker_color=ltv_colors,
                text=scorecard_df["LTV:CAC"].map(lambda v: f"{v:.2f}x"),
                textposition="outside",
                textfont=dict(color="#111827", size=11),
            )
        )
        fig_ltv.add_hline(
            y=3.0,
            line_dash="dash",
            line_color="#1F2937",
            line_width=1.2,
            annotation_text="3.0x Benchmark",
            annotation_position="top right",
            annotation_font=dict(color="#4B5563", size=11),
        )
        style_chart(fig_ltv, "12-Month LTV:CAC Ratio by Channel", yaxis_title="LTV : CAC Multiple")
        fig_ltv.update_layout(showlegend=False, yaxis_range=[0, max(scorecard_df["LTV:CAC"].max() * 1.18, 3.6)])
        st.plotly_chart(fig_ltv, use_container_width=True)

    with c_right:
        pb_colors = ["#2563EB" if v <= 4.0 else "#94A3B8" for v in scorecard_df["Payback Period (Months)"]]
        fig_pb = go.Figure(
            go.Bar(
                x=scorecard_df["Channel"],
                y=scorecard_df["Payback Period (Months)"],
                marker_color=pb_colors,
                text=scorecard_df["Payback Period (Months)"].map(lambda v: f"{v:.1f} mo"),
                textposition="outside",
                textfont=dict(color="#111827", size=11),
            )
        )
        fig_pb.add_hline(
            y=4.0,
            line_dash="dash",
            line_color="#1F2937",
            line_width=1.2,
            annotation_text="4.0-Month Cap",
            annotation_position="top right",
            annotation_font=dict(color="#4B5563", size=11),
        )
        style_chart(fig_pb, "CAC Payback Period (Months) by Channel", yaxis_title="Months to Recover CAC")
        fig_pb.update_layout(
            showlegend=False,
            yaxis_range=[0, max(scorecard_df["Payback Period (Months)"].max() * 1.18, 4.8)],
        )
        st.plotly_chart(fig_pb, use_container_width=True)

    st.markdown('<div class="section-title">Channel Scorecard</div>', unsafe_allow_html=True)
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
# VIEW 2: Cohorts
# ------------------------------------------------------------------
elif active_view == "Cohorts":
    st.markdown(
        '<div class="section-title">Monthly Cohort Retention (% Active Subscribers)</div>',
        unsafe_allow_html=True,
    )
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
            textfont={"size": 11, "color": "#111827"},
            colorscale=[[0.0, "#F9FAFB"], [0.5, "#DBEAFE"], [1.0, "#60A5FA"]],
            zmin=0,
            zmax=100,
            hoverongaps=False,
            colorbar=dict(title="Retention %", tickfont=dict(color="#4B5563")),
        )
    )
    style_chart(fig_heat, "Cohort Retention Triangle (M0 to M11)", yaxis_title="Acquisition Cohort", height=420)
    fig_heat.update_layout(
        yaxis=dict(autorange="reversed", title="Acquisition Cohort", showgrid=False),
        xaxis=dict(title="Subscription Month (M0 = Acquisition)", showgrid=False),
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
            color_discrete_sequence=["#2563EB", "#1F2937", "#64748B", "#94A3B8"],
            labels={
                "month_number": "Month Number",
                "retention_pct": "Active Retention (%)",
                "channel": "Channel",
            },
        )
        style_chart(fig_ch_curve, "Retention Curve by Acquisition Channel", yaxis_title="Active Retention (%)")
        fig_ch_curve.update_layout(yaxis=dict(range=[0, 105], gridcolor="#F3F4F6"))
        st.plotly_chart(fig_ch_curve, use_container_width=True)

    with r_right:
        pt_curves = compute_retention_curves(cust_f, ords_f, group_col="promo_tier")
        fig_pt_curve = px.line(
            pt_curves,
            x="month_number",
            y="retention_pct",
            color="promo_tier",
            markers=True,
            labels={
                "month_number": "Month Number",
                "retention_pct": "Active Retention (%)",
                "promo_tier": "Promo Tier",
            },
            color_discrete_map={
                "No_Promo": "#2563EB",
                "15pct_Off": "#64748B",
                "30pct_Off": "#DC2626",
            },
        )
        style_chart(fig_pt_curve, "Retention Curve by Promo Tier (Month-1 Drop)", yaxis_title="Active Retention (%)")
        fig_pt_curve.update_layout(yaxis=dict(range=[0, 105], gridcolor="#F3F4F6"))
        st.plotly_chart(fig_pt_curve, use_container_width=True)

# ------------------------------------------------------------------
# VIEW 3: Profit Simulator
# ------------------------------------------------------------------
elif active_view == "Profit Simulator":
    st.markdown(
        '<div class="section-title">Promotional Discount Impact: Gross Revenue vs. Contribution Margin</div>',
        unsafe_allow_html=True,
    )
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
            color_discrete_sequence=["#94A3B8", "#1F2937", "#2563EB"],
        )
        style_chart(fig_can, "Gross Revenue vs. Contribution Margin by Promo Tier", yaxis_title="USD ($)")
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

    st.markdown('<hr class="hairline">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Channel Mix & Margin Simulator</div>', unsafe_allow_html=True)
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
    m3.metric("Baseline Gross Revenue", f"${sim['baseline_gross_revenue']:,.0f}")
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
                textfont=dict(color="#111827", size=11),
                increasing={"marker": {"color": "#059669"}},
                decreasing={"marker": {"color": "#DC2626"}},
                totals={"marker": {"color": "#1F2937"}},
                connector={"line": {"color": "#E5E7EB", "width": 1}},
            )
        )
        style_chart(fig_wf, "Net Profit Bridge: Baseline to Projected Plan", yaxis_title="USD ($)", height=380)
        fig_wf.update_layout(showlegend=False)
        st.plotly_chart(fig_wf, use_container_width=True)

    with w_right:
        comp_df = pd.DataFrame(
            {
                "Scenario": ["Baseline", "Baseline", "Projected Plan", "Projected Plan"],
                "Metric": ["Gross Revenue", "Net Profit", "Gross Revenue", "Net Profit"],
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
            color_discrete_map={
                "Gross Revenue": "#94A3B8",
                "Net Profit": "#2563EB",
            },
        )
        style_chart(fig_comp, "Gross Revenue vs. Net Profit", yaxis_title="USD ($)", height=380)
        st.plotly_chart(fig_comp, use_container_width=True)

# ------------------------------------------------------------------
# VIEW 4: Notes
# ------------------------------------------------------------------
elif active_view == "Notes":
    st.markdown('<div class="section-title">Metric Definitions &amp; Methodology</div>', unsafe_allow_html=True)
    guides = [
        (
            "12-Month Lifetime Value (LTV — Contribution Margin)",
            "Total contribution margin generated per acquired subscriber across Months 0 through 11 after subtracting discounts, product COGS, and shipping costs. Calculating LTV on contribution margin rather than gross revenue avoids overvaluing high-discount orders.",
        ),
        (
            "Customer Acquisition Cost (CAC)",
            "Total acquisition spend divided by newly acquired subscribers in a channel. Shifting budget away from sub-3.0x LTV:CAC channels toward higher-intent acquisition improves capital efficiency, subject to diminishing marginal returns.",
        ),
        (
            "CAC Payback Period (Months)",
            "Months required for cumulative contribution margin to recover upfront acquisition spend, computed via linear interpolation across monthly cash contribution. Keeping payback under 4.0 months limits working-capital strain.",
        ),
        (
            "Right-Censoring Adjustment",
            "Newer cohorts (such as 2025-10 through 2025-12) have fewer observed months than January 2025. For each tenure month m (0..11), monthly contribution margin and active counts are divided only by eligible subscribers whose cohort has elapsed at least m months.",
        ),
        (
            "Promotional Discount Erosion",
            "Steep Month-0 discounts (such as 30% off) lift initial gross revenue while compressing unit margin and attracting price-sensitive buyers who churn heavily at Month 1, resulting in LTV:CAC below 1.0x.",
        ),
    ]
    for title, body in guides:
        st.markdown(
            f'<div class="note-card"><h4>{title}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )
