import pandas as pd


def get_top_drivers(feature_names, importances, top_n: int = 10) -> pd.DataFrame:
    df_imp = pd.DataFrame({
        "Feature": list(feature_names),
        "Importance": list(importances),
    })
    return df_imp.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)


def explain_customer_risk(row: pd.Series) -> str:
    reasons = []
    if "Contract" in row and str(row["Contract"]).lower().startswith("month"):
        reasons.append("Month-to-month contract")
    if "tenure" in row and pd.notna(row["tenure"]) and float(row["tenure"]) < 12:
        reasons.append("Low tenure (< 12 months)")
    if "MonthlyCharges" in row and pd.notna(row["MonthlyCharges"]) and float(row["MonthlyCharges"]) > 75:
        reasons.append("High monthly charges")
    if not reasons:
        reasons.append("Combined service & billing profile")
    return ", ".join(reasons)
