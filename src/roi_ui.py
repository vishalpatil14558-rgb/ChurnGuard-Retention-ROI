import pandas as pd
import plotly.express as px
import streamlit as st
from src.offer_profitability import evaluate_offer_profitability, recommend_profitable_offer


def render_roi_simulator_section(default_monthly: float = 70.0, default_target: int = 1869, scored_df: pd.DataFrame | None = None):
    st.subheader("Retention ROI & Budget Simulator (Cost vs. Saved Revenue)")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target_cust = st.number_input("Customers to Target", min_value=1, value=max(int(default_target), 100), step=50)
    with c2:
        offer_cost = st.number_input("Offer Cost / Customer ($)", min_value=0.0, value=15.0, step=1.0)
    with c3:
        save_rate = st.slider("Expected Save Rate (%)", min_value=1, max_value=90, value=50)
    with c4:
        extra_months = st.slider("Extra Months Retained", min_value=1, max_value=24, value=10)

    campaign_cost = target_cust * offer_cost
    saved_customers = target_cust * (save_rate / 100.0)
    gross_saved_rev = saved_customers * extra_months * float(default_monthly)
    net_profit = gross_saved_rev - campaign_cost
    roi_pct = ((net_profit / campaign_cost) * 100) if campaign_cost > 0 else 0.0

    if net_profit > 0:
        st.success(f"Profitable Strategy: Net Profit **${net_profit:,.0f}** (**{roi_pct:.0f}% ROI**) vs **${campaign_cost:,.0f}** Offer Cost.")
    else:
        st.error(f"Not Profitable: Offer cost exceeds retained revenue by **${abs(net_profit):,.0f}**. Reduce offer cost or focus on high-risk/high-ARPU customers.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Campaign Cost", f"${campaign_cost:,.0f}")
    m2.metric("Est. Saved Customers", f"{saved_customers:,.1f}")
    m3.metric("Gross Saved Revenue", f"${gross_saved_rev:,.0f}")
    m4.metric("Net Profit", f"${net_profit:,.0f}", delta=f"ROI: {roi_pct:.0f}%")

    chart_df = pd.DataFrame({
        "Category": ["Campaign Cost", "Gross Saved Revenue", "Net Profit"],
        "Amount ($)": [campaign_cost, gross_saved_rev, net_profit],
    })
    fig = px.bar(chart_df, x="Category", y="Amount ($)", color="Category", text_auto=".2s", title="Campaign Cost vs. Saved Revenue vs. Net Profit")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    if scored_df is not None and not scored_df.empty and "Churn_Risk_Pct" in scored_df.columns:
        st.divider()
        st.subheader("Per-Customer Offer Profitability Check (Will Offering Make Net Profit?)")
        min_risk = st.slider("Minimum Churn Risk (%)", min_value=0, max_value=95, value=60)
        sub = scored_df[scored_df["Churn_Risk_Pct"] >= min_risk].copy().sort_values("Churn_Risk_Pct", ascending=False)
        sub["Expected_Net_Profit_$"] = sub.apply(
            lambda r: evaluate_offer_profitability(r["Churn_Risk_Pct"], r.get("MonthlyCharges", default_monthly), offer_cost, extra_months)["expected_net_profit"],
            axis=1,
        )
        sub["Profitable_Offer?"] = sub["Expected_Net_Profit_$"].apply(lambda v: "Yes" if v > 0 else "No")
        sub["Offer_Recommendation"] = sub.apply(
            lambda r: recommend_profitable_offer(r["Churn_Risk_Pct"], r.get("MonthlyCharges", default_monthly), offer_cost, extra_months),
            axis=1,
        )
        show_cols = [c for c in ["customerID", "Contract", "tenure", "MonthlyCharges", "Churn_Risk_Pct", "Expected_Net_Profit_$", "Profitable_Offer?", "Offer_Recommendation"] if c in sub.columns]
        st.dataframe(sub[show_cols].head(50), use_container_width=True)
