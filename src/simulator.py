def simulate_retention_roi(
    target_customers: int,
    offer_cost: float,
    save_rate_pct: float,
    extra_months: int,
    avg_monthly_charge: float,
) -> dict:
    campaign_cost = float(target_customers) * float(offer_cost)
    saved_customers = float(target_customers) * (float(save_rate_pct) / 100.0)
    gross_revenue = saved_customers * float(avg_monthly_charge) * float(extra_months)
    net_benefit = gross_revenue - campaign_cost
    roi_pct = ((net_benefit / campaign_cost) * 100.0) if campaign_cost > 0 else 0.0

    return {
        "campaign_cost": campaign_cost,
        "saved_customers": saved_customers,
        "gross_revenue": gross_revenue,
        "net_benefit": net_benefit,
        "roi_pct": roi_pct,
    }
