# Final Year Project: ChurnGuard + Retention ROI Studio

An end-to-end Telecom Customer Churn Prediction, Explainability (SHAP), SQLite Monitoring, and Retention ROI & Offer Profitability Studio built with Python and Streamlit.

## Problem Statement
Telecom operators lose recurring revenue when high-risk customers churn without timely, cost-effective retention action. Sending blanket discounts hurts margins, while missing at-risk customers causes revenue loss. This project combines machine learning churn prediction with per-offer Net Profit (Retained Revenue - Offer Cost) and campaign ROI evaluation.

## Key Modules & Features
- Agent View: Real-time churn risk gauge, recommended retention actions, SHAP-style factor breakdown, Email/SMS retention templates, and per-customer Offer Profitability check.
- Bulk Analysis: Batch CSV scoring with risk tiers and expected net profit per customer.
- ROI & Offer Profit Simulator: Campaign budget, expected extra tenure, retention lift, and ROI modeling.
- Live Monitor: Real-time simulated customer stream logged to SQLite with risk trend tracking.
- Executive View: High-risk customer queue, monthly revenue at risk, contract-wise risk breakdown, and audit report export.
- Model Insights & About: Model benchmark comparison and top churn-driving factors.

## Repository Structure
- app.py - Main Streamlit application
- train_pipeline.py - End-to-end model training and artifact generation pipeline
- src/offer_profitability.py - Expected retained revenue, net profit, and profitable offer recommendation logic
- src/roi_ui.py - Retention ROI & budget simulation UI
- src/explain.py, src/retention.py, src/simulator.py, src/report.py, src/database.py - Supporting analytics and persistence modules
- notebooks/ - Exploratory Data Analysis (01_eda.ipynb) and Model Building (02_model_building.ipynb)
- models/ - Trained models, scaler, feature columns, threshold, and model_comparison.csv
- Data/ - Telco churn datasets

## How to Run Locally
.\.venv\Scripts\python.exe -m streamlit run app.py
