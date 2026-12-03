def build_executive_summary(
    total_customers: int,
    churn_rate_pct: float,
    lost_mrr: float,
    sim_result: dict,
) -> str:
    return (
        f"# Telecom Churn & Retention Executive Summary\n\n"
        f"- **Total Customers Analyzed:** {total_customers:,}\n"
        f"- **Baseline Churn Rate:** {churn_rate_pct:.1f}%\n"
        f"- **Lost Monthly Revenue (MRR):** ${lost_mrr:,.0f}\n\n"
        f"## Retention Campaign Simulation\n"
        f"- **Campaign Cost:** ${sim_result['campaign_cost']:,.0f}\n"
        f"- **Estimated Saved Customers:** {sim_result['saved_customers']:,.1f}\n"
        f"- **Gross Retained Revenue:** ${sim_result['gross_revenue']:,.0f}\n"
        f"- **Net Benefit:** ${sim_result['net_benefit']:,.0f}\n"
        f"- **Estimated ROI:** {sim_result['roi_pct']:.0f}%\n"
    )
