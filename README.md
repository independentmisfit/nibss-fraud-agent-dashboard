Markdown
# NIBSS Fraud Agent Dashboard

An interactive Streamlit application for investigating Nigeria Inter-Bank Settlement System (NIBSS) electronic payment fraud cases using a Gemini-powered agent, a leakage-corrected XGBoost model, human-in-the-loop approval gating, and voice output.

- **Live App (Voice Output):** [Streamlit Deployment](https://nibss-fraud-agent-dashboard-alsehqdn92zuixtbygbqcd.streamlit.app/#voice-output)
- **Repository:** [independentmisfit/nibss-fraud-agent-dashboard](https://github.com/independentmisfit/nibss-fraud-agent-dashboard/tree/main)
- **Base Project:** [independentmisfit/NIBSS-FRAUD](https://github.com/independentmisfit/NIBSS-FRAUD)

---

## Overview

This project builds on [`NIBSS-FRAUD`](https://github.com/independentmisfit/NIBSS-FRAUD) in two ways:

1. **Leakage & Validation Fixes:** Retrains the XGBoost classifier with a customer-grouped split (`GroupShuffleSplit`) and removes whole-dataset look-ahead features and derived risk scores.
2. **Agentic Investigation & Review UI:** Wraps the trained model (`fraud_model.joblib`) and preprocessor (`preprocessor.joblib`) in three agent tools, logs every step, enforces human approval for non-`APPROVE` recommendations, and provides voice output on the live app.

---

## Key Features

- **Three-Tool Investigation Agent (`agent.py`):** Queries `get_fraud_score`, `get_account_history`, and `check_transaction_velocity` against full transaction records with automatic function calling disabled so every tool call and error is logged and displayed.
- **Fail-Safe Approval Gate (`app.py`):** Recommends `APPROVE`, `HOLD FOR REVIEW`, or `ESCALATE`, blocks auto-approval if a score is missing or a tool fails, and records reviewer decisions in a session log.
- **Voice Output:** Audio playback of investigation outputs is available on the live Streamlit deployment (`#voice-output`).
- **Leakage & Bias Checks:** Addresses customer overlap and look-ahead features, with seasonality bias testing conducted separately from the training script.

---

## Repository Contents

| File / Artifact | Role |
|---|---|
| `app.py` | Streamlit UI, transaction selector, tool trace viewer, review log, and voice-output integration |
| `agent.py` | Gemini agent loop, tool definitions, decision parser, and fail-safe gating |
| `train_final_model.py` | Customer-grouped XGBoost training pipeline with SMOTE on training folds and artifact export |
| `check_tools.py` | Standalone verification script to run tools and compare fraud vs. legitimate probabilities without Gemini |
| `write_requirements.py` | Pins exact installed package versions into `requirements.txt` |
| `demo_transactions_full.csv` | Held-out sample transactions (40 rows: 15 fraud, 25 non-fraud) for interactive demos |
| `preprocessor.joblib` | Fitted `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) |
| `fraud_model.joblib` | Saved `XGBClassifier` artifact |

---

## Methodology Fixes & Model Configuration

- **Customer-Grouped Split:** Uses `GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)` on `customer_id` so no customer appears in both train and test.
- **Dropped Leakage Columns:** Removes ID/label columns (`transaction_id`, `customer_id`, `timestamp`, `fraud_technique`, `is_fraud`, `date`, `day_of_week_name`), look-ahead aggregates (`tx_count_total`, `amount_mean_total`, `amount_std_total`, `channel_diversity`, `location_diversity`, `online_channel_ratio`, `amount_vs_mean_ratio`), and derived scores (`velocity_score`, `composite_risk`).
- **Imbalance Handling:** Applies `SMOTE` only to the training split while keeping the held-out test set at its natural fraud rate.
- **XGBoost Configuration & Provenance:** The `XGBClassifier` hyperparameters (`n_estimators=200`, `max_depth=8`, `learning_rate=0.15`, `subsample=0.9`, `colsample_bytree=0.9`, `scale_pos_weight=1.5`, `tree_method="hist"`, `device="cuda"`, `random_state=42`, switched to CPU booster parameters before saving) are carried over from the underlying [`NIBSS-FRAUD`](https://github.com/independentmisfit/NIBSS-FRAUD) project, where the improved model configuration was established using stratified K-fold cross-validation.
- **Seasonality Bias Testing:** Tested for temporal/seasonality bias across transaction periods. *(Add specific slices, metrics, and findings once documented in the repo.)*

### Reported Results

| Evaluation Setup | PR AUC | Notes |
|---|---:|---|
| All features, random split (baseline) | 0.865 | Reference benchmark from earlier exploratory run; subject to customer/row leakage |
| All features, customer-grouped split | 0.836 | Reference benchmark; retains look-ahead features |
| **Final model (no look-ahead features)** | **~0.77** | Held-out customer-grouped split; ROC AUC ~0.96, precision 1.00, recall 0.63 at 0.5 threshold |

---

## Quick Start

```bash
git clone [https://github.com/independentmisfit/nibss-fraud-agent-dashboard.git](https://github.com/independentmisfit/nibss-fraud-agent-dashboard.git)
cd nibss-fraud-agent-dashboard
pip install -r requirements.txt
python check_tools.py
streamlit run app.py
