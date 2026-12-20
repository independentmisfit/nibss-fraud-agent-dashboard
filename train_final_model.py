"""train_final_model.py

Retrains the NIBSS fraud model without the features that use future information,
tests it on customers the model has never seen, and saves everything the Streamlit
agent needs.

Why this exists: the original notebook split rows at random and kept features that
the data dictionary says use the entire dataset. This script fixes both:
  1. The split is by customer, so no customer appears in both train and test.
  2. Whole-dataset customer features, and the two scores built from them, are removed.

Run:   python train_final_model.py path/to/nibss_fraud_dataset.csv
Needs: pandas, scikit-learn, imbalanced-learn, xgboost, joblib
"""
import sys

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.metrics import auc, classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/nibss_fraud_dataset.csv"
RANDOM_STATE = 42
DEVICE = "cuda"  # falls back to CPU automatically (with a warning) if no GPU is found

# Never used as model inputs
ID_AND_LABEL_COLS = ["transaction_id", "customer_id", "timestamp", "fraud_technique", "is_fraud",
                     "date", "day_of_week_name"]

# The data dictionary says these use the whole dataset, including later transactions
LOOK_AHEAD_COLS = ["tx_count_total", "amount_mean_total", "amount_std_total",
                   "channel_diversity", "location_diversity",
                   "online_channel_ratio", "amount_vs_mean_ratio"]

# Built from the whole-dataset columns above
DERIVED_FROM_LOOK_AHEAD = ["velocity_score", "composite_risk"]


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)
    y = df["is_fraud"]
    X = df.drop(columns=ID_AND_LABEL_COLS + LOOK_AHEAD_COLS + DERIVED_FROM_LOOK_AHEAD, errors="ignore")

    numeric = X.select_dtypes(include=["int64", "float64", "bool"]).columns
    categorical = [c for c in X.columns if c not in numeric]
    print(f"Model inputs: {X.shape[1]} raw columns ({len(numeric)} numeric, {len(categorical)} categorical)")

    # 1. Split by customer: nobody appears on both sides
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=df["customer_id"]))
    shared = set(df.iloc[train_idx]["customer_id"]) & set(df.iloc[test_idx]["customer_id"])
    print(f"Fraud rows in test: {int(y.iloc[test_idx].sum())} | customers shared between train and test: {len(shared)}")

    # 2. Preprocess (fit on the training customers only)
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    X_train = preprocessor.fit_transform(X.iloc[train_idx])
    X_test = preprocessor.transform(X.iloc[test_idx])

    # 3. SMOTE on the training data only; the test set keeps its natural fraud rate
    X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y.iloc[train_idx])

    # 4. Train
    model = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.15,
                          subsample=0.9, colsample_bytree=0.9, scale_pos_weight=1.5,
                          tree_method="hist", device=DEVICE, random_state=RANDOM_STATE)
    model.fit(X_res, y_res)

    # 5. Evaluate on unseen customers
    probs = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y.iloc[test_idx], probs)
    print(f"PR AUC:  {auc(recall, precision):.4f}")
    print(f"ROC AUC: {roc_auc_score(y.iloc[test_idx], probs):.4f}")
    print(classification_report(y.iloc[test_idx], (probs >= 0.5).astype(int), digits=3))

    # 6. Save for the Streamlit agent
    model.get_booster().set_param({"device": "cpu"})
    joblib.dump(preprocessor, "preprocessor.joblib")
    joblib.dump(model, "fraud_model.joblib")

    # 7. Small demo file from the unseen customers. It keeps every column, because the
    #    agent's tools read the full transaction record.
    held_out = df.iloc[test_idx].drop(columns=["fraud_technique"], errors="ignore")
    demo = pd.concat([
        held_out[held_out["is_fraud"] == 1].sample(15, random_state=1),
        held_out[held_out["is_fraud"] == 0].sample(25, random_state=1),
    ]).sample(frac=1, random_state=1)
    demo.to_csv("demo_transactions_full.csv", index=False)
    print("Saved preprocessor.joblib, fraud_model.joblib, demo_transactions_full.csv")


if __name__ == "__main__":
    main()
