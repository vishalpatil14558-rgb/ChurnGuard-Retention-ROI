def evaluate_offer_profitability(
    risk_pct: float,
    monthly_charges: float = 70.0,
    offer_cost: float = 15.0,
    extra_months: int = 10,
) -> dict:
    churn_prob = max(0.0, min(float(risk_pct) / 100.0, 1.0))
    expected_retained_rev = churn_prob * float(monthly_charges) * float(extra_months)
    expected_net_profit = expected_retained_rev - float(offer_cost)
    return {
        "expected_retained_rev": round(expected_retained_rev, 2),
        "expected_net_profit": round(expected_net_profit, 2),
        "is_profitable": expected_net_profit > 0,
    }


def recommend_profitable_offer(
    risk_pct: float,
    monthly_charges: float = 70.0,
    offer_cost: float = 15.0,
    extra_months: int = 10,
) -> str:
    info = evaluate_offer_profitability(risk_pct, monthly_charges, offer_cost, extra_months)
    if not info["is_profitable"]:
        return f"Skip paid offer (Net ${info['expected_net_profit']:.0f}) — low-cost check-in only"
    if risk_pct >= 70:
        disc = max(10.0, round(float(monthly_charges) * 0.15, 0))
        return f"Profitable (+${info['expected_net_profit']:.0f}): ~${disc:.0f}/mo loyalty + 12-mo lock"
    if risk_pct >= 40:
        return f"Profitable (+${info['expected_net_profit']:.0f}): Data/Speed add-on or 6-mo bundle"
    return f"Low risk (+${info['expected_net_profit']:.0f}): Standard check-in"
