# 🚀 ChurnGuard + Retention ROI Studio

### AI-Powered Telecom Customer Churn Prediction & Retention Optimization

ChurnGuard is an end-to-end Machine Learning application designed to predict telecom customer churn, explain prediction results, monitor customer risk, and evaluate profitable customer retention strategies.

Built using Python, Streamlit, XGBoost, SHAP, and SQLite.

## 🎯 Problem Statement

Telecom companies lose recurring revenue when customers leave their services. Identifying high-risk customers early and providing cost-effective retention offers can help reduce customer churn.

ChurnGuard combines Machine Learning-based churn prediction with explainable AI and ROI-based retention analysis to support better business decisions.

## ✨ Key Features

### 1. Agent View
- Customer churn risk prediction.
- Risk gauge and recommended retention actions.
- SHAP-based prediction explanations.
- Email/SMS retention templates.
- Individual customer offer profitability analysis.

### 2. Bulk Analysis
- Upload customer CSV files.
- Predict churn for multiple customers.
- Categorize customers by risk level.
- Estimate expected net profit.

### 3. ROI & Offer Profit Simulator
- Campaign budget simulation.
- Retention lift estimation.
- Expected additional customer tenure.
- Campaign ROI and profitability analysis.

### 4. Live Monitor
- Simulated real-time customer monitoring.
- SQLite-based activity logging.
- Customer risk trend tracking.

### 5. Executive View
- High-risk customer identification.
- Monthly revenue at risk.
- Contract-wise churn analysis.
- Audit report export.

### 6. Model Insights
- Machine Learning model comparison.
- Important churn-driving factors.
- Model performance insights.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Streamlit | Interactive Web Application |
| XGBoost | Churn Prediction |
| Scikit-learn | Machine Learning |
| SHAP | Model Explainability |
| Pandas & NumPy | Data Processing |
| SQLite | Database & Monitoring |
| Matplotlib / Seaborn | Data Visualization |

## 📂 Project Structure

```text
ChurnGuard-Retention-ROI/
│
├── app.py
├── train_pipeline.py
├── requirements.txt
│
├── Data/
│   ├── sample_customers.csv
│   ├── telco_churn.csv
│   └── telco_clean.csv
│
├── models/
│   ├── best_model.pkl
│   ├── gb_model.pkl
│   ├── logistic_model.pkl
│   ├── rf_model.pkl
│   ├── scaler.pkl
│   ├── columns.pkl
│   └── threshold.pkl
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_building.ipynb
│
└── src/
    ├── offer_profitability.py
    ├── roi_ui.py
    ├── explain.py
    ├── retention.py
    ├── simulator.py
    ├── report.py
    └── database.py
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vishalpatil14558-rgb/ChurnGuard-Retention-ROI.git
```

### 2. Navigate to Project Folder

```bash
cd ChurnGuard-Retention-ROI
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Dataset

This project uses the IBM Telco Customer Churn dataset obtained from Kaggle.

The dataset contains telecom customer information used for churn analysis and Machine Learning model development.

Dataset Source: IBM Telco Customer Churn – Kaggle.

## 👨‍💻 Developer

**Vishal Khanderao**

B.Tech Artificial Intelligence Student | Aspiring Data Scientist

- GitHub: https://github.com/vishalpatil14558-rgb
- Project: https://github.com/vishalpatil14558-rgb/ChurnGuard-Retention-ROI

---

⭐ If you find this project interesting, feel free to explore the repository!
