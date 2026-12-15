# D2C Subscription Box Unit Economics, Retention & Discount Cannibalization Simulator

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://d2c-unit-economics-si-f6kfgmc8hdajwdt94fep7y.streamlit.app/)
**Live Demo:** https://d2c-unit-economics-si-f6kfgmc8hdajwdt94fep7y.streamlit.app/

An interactive **CFO & Growth Analytics** application built with Python, Streamlit, Plotly, and Pandas to diagnose customer acquisition efficiency, cohort retention decay, and promotional discount cannibalization across 10,000 D2C subscription box customers.

---

## Business Problem & Key Insights

In high-growth D2C subscriptions, top-line **Gross (Vanity) Revenue** often hides unit-economic leakage:
1. **The 30%-Off Promo Trap**: Deep first-box discounts (`30pct_Off`) generate nearly `$195K` in Month-0 gross revenue, yet deliver only `$35K` in Month-0 contribution margin and collapse to `~31%` retention at Month 1—failing to recover CAC (`~0.79x` LTV:CAC).
2. **Channel Divergence**: `Organic_Referral` (`~11.3x` LTV:CAC, `<1 mo` payback) and `Google_Search` (`~4.9x` LTV:CAC, `<2 mo` payback) dramatically outperform `Meta_Ads` (`~1.4x` LTV:CAC, `>5 mo` payback), which over-indexes on steep promo codes.
3. **Actionable Profit Bridge**: Shifting 30% of sub-3x channel spend into high-LTV channels, capping Month-0 promos at 15%, and negotiating `$1.25`/box shipping savings unlocks substantial net profit without chasing unprofitable top-line volume.

---

## Project Architecture

```text
d2c-unit-economics-simulator/
├── .streamlit/
│   └── config.toml             # Dark slate executive theme
├── data/
│   ├── customers.csv           # 10,000 customers across 12 cohorts & 4 channels
│   └── monthly_orders.csv      # Month 0..11 order ledger (rev, COGS, shipping, CM)
├── notebooks/
│   └── walkthrough.ipynb       # End-to-end BA analysis & executive charts
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Deterministic simulator (seed=42)
│   └── analytics.py            # Retention matrix, LTV:CAC, payback & profit simulator
├── tests/
│   └── test_core.py            # Unit tests (unittest)
├── app.py                      # Streamlit CFO & Growth Cockpit
├── INTERVIEW_GUIDE.md          # STAR stories & recruiter Q&A prep
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python -m src.data_generator
python -m unittest discover -s tests -v
streamlit run app.py
```

---

## Dashboard Modules
- **Channel Unit Economics & LTV:CAC**: Grouped LTV:CAC chart with 3.0x benchmark, CAC Payback Period chart with 4-month threshold, and formatted channel scorecard.
- **Cohort Retention Triangle**: Annotated cohort heatmap across 12 acquisition cohorts (`M0–M11`) plus censoring-adjusted retention curves by channel and promo tier.
- **Discount Cannibalization & Profit Simulator**: Interactive sliders for budget reallocation, Month-0 promo capping, and shipping savings driving a live Net Profit Waterfall bridge.
- **Plain-English BA Guide**: Executive glossary translating LTV, CAC, Payback Period, Contribution Margin, and Discount Cannibalization.
