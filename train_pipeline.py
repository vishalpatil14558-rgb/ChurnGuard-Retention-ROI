from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "models"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

MODELS_DIR.mkdir(exist_ok=True)
NOTEBOOKS_DIR.mkdir(exist_ok=True)

raw_path = DATA_DIR / "telco_churn.csv"
if not raw_path.exists():
    raw_path = BASE_DIR / "data" / "telco_churn.csv"

df = pd.read_csv(raw_path)
df.columns = [c.strip() for c in df.columns]

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

if "Churn" in df.columns:
    df["Churn_Flag"] = df["Churn"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
else:
    df["Churn_Flag"] = 0

df.to_csv(DATA_DIR / "telco_clean.csv", index=False)
df.sample(min(25, len(df)), random_state=42).to_csv(DATA_DIR / "sample_customers.csv", index=False)

drop_cols = [c for c in ["customerID", "Churn", "Churn_Flag"] if c in df.columns]
X_raw = df.drop(columns=drop_cols)
y = df["Churn_Flag"]

X_encoded = pd.get_dummies(X_raw, drop_first=True).fillna(0)
feature_cols = list(X_encoded.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, random_state=42),
        True,
        MODELS_DIR / "logistic_model.pkl",
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        False,
        MODELS_DIR / "rf_model.pkl",
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=42),
        False,
        MODELS_DIR / "gb_model.pkl",
    ),
}

results = []
best_name = None
best_auc = -1.0
best_estimator = None

for name, (clf, use_scaled, out_path) in models.items():
    tr_x = X_train_scaled if use_scaled else X_train
    te_x = X_test_scaled if use_scaled else X_test
    clf.fit(tr_x, y_train)
    preds = clf.predict(te_x)
    probs = clf.predict_proba(te_x)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs) if y_test.nunique() > 1 else 0.5

    joblib.dump(clf, out_path)
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4),
    })

    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_estimator = clf

comp_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
comp_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

joblib.dump(best_estimator, MODELS_DIR / "best_model.pkl")
joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
joblib.dump(feature_cols, MODELS_DIR / "columns.pkl")
joblib.dump(0.50, MODELS_DIR / "threshold.pkl")

print("Pipeline completed. Best model:", best_name, "| ROC-AUC:", round(best_auc, 4))