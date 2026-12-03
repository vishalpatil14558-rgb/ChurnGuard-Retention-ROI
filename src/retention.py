def classify_risk_tier(risk_pct: float) -> str:
    if risk_pct >= 70:
        return "High Risk"
    if risk_pct >= 40:
        return "Medium Risk"
    return "Low Risk"


def recommend_offer(risk_pct: float, monthly_charges: float = 65.0) -> str:
    if risk_pct >= 70:
        return f"Priority Loyalty Discount (~${max(10.0, round(monthly_charges * 0.15, 0)):.0f}/mo) + 12-mo plan lock"
    if risk_pct >= 40:
        return "Data/Speed Bonus or 6-mo discounted bundle"
    return "Standard engagement check-in"
