# D2C Unit Economics & Retention

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://d2c-unit-economics-si-f6kfgmc8hdajwdt94fep7y.streamlit.app/)
**Live Demo:** https://d2c-unit-economics-si-f6kfgmc8hdajwdt94fep7y.streamlit.app/

An interactive **D2C Unit Economics & Retention** analysis application built with Python, Streamlit, Plotly, and Pandas to evaluate customer acquisition efficiency, cohort retention decay, and promotional discount impact across 10,000 subscription box customers.

---

## Business Problem & Key Insights

In D2C subscription businesses, top-line **Gross Revenue** often masks unit-economic losses:
1. **The 30%-Off Promo Trap**: Deep first-box discounts (`30pct_Off`) generate nearly `$195K` in Month-0 gross revenue, yet deliver only `$35K` in Month-0 contribution margin and drop to `~31%` retention at Month 1—failing to recover CAC (`~0.79x` LTV:CAC).
2. **Channel Divergence**: `Organic_Referral` (`~11.3x` LTV:CAC, `<1 mo` payback) and `Google_Search` (`~4.9x` LTV:CAC, `<2 mo` payback) outperform `Meta_Ads` (`~1.4x` LTV:CAC, `>5 mo` payback), which carries a higher share of steep promotional orders.
3. **Actionable Profit Bridge**: Shifting 30% of sub-3x channel spend into higher-LTV channels, capping Month-0 promos at 15%, and negotiating `$1.25`/box shipping savings increases net profit without chasing low-margin order volume.

---

## Project Architecture

```text
d2c-unit-economics-simulator/
├── .streamlit/
│   └── config.toml             # Light minimalist theme
├── data/
│   ├── customers.csv           # 10,000 customers across 12 cohorts & 4 channels
│   └── monthly_orders.csv      # Month 0..11 order ledger (rev, COGS, shipping, CM)
├── notebooks/
│   └── walkthrough.ipynb       # End-to-end analysis & charts
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Deterministic simulator (seed=42)
│   └── analytics.py            # Retention matrix, LTV:CAC, payback & profit simulator
├── tests/
│   └── test_core.py            # Unit tests (unittest)
├── app.py                      # Streamlit application
├── INTERVIEW_GUIDE.md          # STAR stories & interview Q&A prep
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

## Application Views
- **Unit Economics**: Channel LTV:CAC chart with 3.0x benchmark, CAC Payback Period chart with 4.0-month cap, and formatted channel scorecard.
- **Cohorts**: Annotated cohort retention triangle across 12 acquisition cohorts (`M0–M11`) plus right-censoring-adjusted retention curves by channel and promo tier.
- **Profit Simulator**: Promo-tier margin comparison plus interactive sliders for budget reallocation, Month-0 promo capping, and shipping savings driving a Net Profit waterfall bridge.
- **Notes**: Definitions and methodology for 12M LTV, CAC, Payback Period, right-censoring adjustment, and promotional discount erosion.
