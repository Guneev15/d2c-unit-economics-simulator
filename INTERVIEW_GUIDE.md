# Interview Guide — D2C Unit Economics & Discount Cannibalization Simulator

## 1. 60-Second Elevator Pitch
> "I built a D2C Subscription Box Unit Economics & Retention Simulator covering 10,000 customers across 12 monthly cohorts. Using contribution-margin LTV instead of vanity gross revenue, I uncovered that 30%-off acquisition promos drove high Month-0 sales but collapsed to ~31% retention at Month 1 and delivered <1.0x LTV:CAC. I then built an interactive CFO simulator in Streamlit and Plotly showing how reallocating 30% of budget from underperforming paid social into search/referral, capping discounts at 15%, and trimming shipping by $1.25/order lifts net profit by over 40%."

---

## 2. STAR Behavioral Story

- **Situation**: A subscription e-commerce brand saw growing Month-0 gross revenue from aggressive paid social (`Meta_Ads`) promos (`30pct_Off`), yet blended cash flow and working capital remained tight.
- **Task**: Audit true 12-month unit economics by acquisition channel and promo tier, quantify discount cannibalization, and model an executive turnaround plan.
- **Action**:
  - Built a cohort-level ledger linking acquisition CAC to Month 0–11 orders (`gross_revenue`, `discount_given`, `cogs`, `shipping_cost`, `contribution_margin`).
  - Computed censoring-adjusted 12-month LTV and fractional CAC Payback Period across cohorts so newer cohorts (`2025-10`–`2025-12`) did not bias 12-month estimates downward.
  - Quantified the Month-1 "promo cliff" and built an interactive `simulate_growth_plan` bridge modeling budget reallocation (with diminishing marginal CAC), promo capping, and fulfillment savings.
- **Result**: Demonstrated that `Google_Search` (`~4.9x` LTV:CAC, `1.8 mo` payback) and `Organic_Referral` (`~11.3x` LTV:CAC, `<1 mo` payback) funded healthy growth, while eliminating `30pct_Off` promos and shifting ad mix sharply expanded net profit.

---

## 3. Common Technical & Business Analyst Questions

### Q1: Why calculate LTV using Contribution Margin instead of Revenue?
Revenue LTV ignores COGS, discounts, and fulfillment. A `$68` box with a 30% discount (`$20.40`), `$26` COGS, and `$9.50` shipping leaves only `~$12` of cash contribution—meaning a `$66` CAC takes years to pay back if the customer churns early. Contribution Margin LTV measures true cash generated to recover CAC.

### Q2: How did you handle right-censoring in newer cohorts (e.g., `2025-11`, `2025-12`)?
If you naively divide total 12-month profit by all 10,000 customers, recent cohorts that have only existed for 1–2 months pull LTV downward artificially. Instead, for each tenure month `m` (`0..11`), I divided Month-`m` contribution margin by the count of **eligible customers** whose cohort reached at least month `m`, then summed across `m = 0..11`.

### Q3: Why include diminishing returns in the budget reallocation simulator?
In real paid acquisition, shifting 30% of spend into `Google_Search` does not scale at a flat marginal CAC because high-intent search inventory saturates. Adding a `1 + 0.18 * shift_frac` CAC inflation factor prevents unrealistic linear extrapolation and makes the CFO projection credible.

### Q4: What happens if a CFO removes all discounts tomorrow?
Top-of-funnel conversion volume dips slightly because price-sensitive shoppers drop out, so gross revenue may dip modestly—but average customer quality, Month-1 retention, and net profit rise significantly because you stop subsidizing one-and-done bargain hunters.
