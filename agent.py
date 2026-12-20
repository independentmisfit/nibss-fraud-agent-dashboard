import os
import pandas as pd
import joblib
from google import genai

try:
    import streamlit as st
    is_streamlit = True
except ImportError:
    is_streamlit = False

api_key = None
if is_streamlit:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", None) or st.secrets.get("GOOGLE_API_KEY", None)
    except Exception:
        pass

if not api_key:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get("GOOGLE_API_KEY") or userdata.get("GEMINI_API_KEY")
    except Exception:
        pass

try:
    if api_key:
        client = genai.Client(api_key=api_key)
    else:
        client = None
except Exception as e:
    client = None

try:
    model = joblib.load("fraud_model.joblib")
    preprocessor = joblib.load("preprocessor.joblib")
    demo_df = pd.read_csv("demo_transactions_full.csv")
except Exception as e:
    model = None
    preprocessor = None
    demo_df = None

def evaluate_transaction_by_id(tx_id):
    """Locate a demo transaction by ID, preprocess raw features, and evaluate fraud risk"""
    if demo_df is None or model is None or preprocessor is None:
        return None, "Model artifacts or demo transaction dataset missing."

    # Search for record
    row_match = demo_df[demo_df['transaction_id'] == tx_id]
    if row_match.empty:
        return None, f"Transaction ID {tx_id} not found in database."

    record = row_match.iloc[0]

    # Order columns exactly as defined in ColumnTransformer index and categorical arrays
    raw_cols = [
        'amount', 'hour', 'day_of_week', 'month', 'is_weekend', 'is_peak_hour',
        'tx_count_24h', 'amount_sum_24h', 'amount_mean_7d', 'amount_std_7d',
        'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos',
        'amount_log', 'amount_rounded', 'merchant_risk_score',
        'channel', 'merchant_category', 'bank', 'location', 'age_group'
    ]

    # Extract features directly from record as a dict
    mapped_data = {}
    for col in raw_cols:
        mapped_data[col] = record.get(col)

    # Reshape to DataFrame
    raw_input_df = pd.DataFrame([mapped_data])

    # Preprocess raw columns using ColumnTransformer
    try:
        pred_input = preprocessor.transform(raw_input_df)
    except Exception as e:
        return None, f"Failed to preprocess transaction: {e}"

    # Get fraud probability estimate
    probabilities = model.predict_proba(pred_input)[0]
    fraud_prob = float(probabilities[1])

    # Compile indicators
    metrics = {
        'assessment': {
            'transaction_id': tx_id,
            'fraud_probability': fraud_prob,
            'model_view': 'fraud likely' if fraud_prob >= 0.5 else 'normal',
            'threshold_used': 0.5
        },
        'customer': {
            'customer_id': str(record.get('customer_id', 'N/A')),
            'age_group': str(record.get('age_group', 'N/A')),
            'total_past_transactions': int(record.get('tx_count_total', 0)),
            'historical_average_amount': float(record.get('amount_mean_total', 0.0))
        },
        'velocity': {
            'transactions_last_24h': int(record.get('tx_count_24h', 1)),
            'amount_last_24h_ngn': float(record.get('amount_sum_24h', 0.0)),
            'velocity_flag': 'suspicious' if float(record.get('velocity_score', 0)) > 0.7 else 'normal'
        }
    }
    return metrics, None

def run_fraud_investigation(tx_id):
    """Synthesizes automated forensic report using Gemini API"""
    metrics, err = evaluate_transaction_by_id(tx_id)
    if err:
        return f"Investigation halted: {err}"

    if client is None:
        return "Investigation output: Gemini API key is missing or invalid. Check Streamlit Secrets or Environment Keys."

    prompt = f"""
    You are an expert NIBSS Fraud Investigator. Formulate a concise forensic report for the following transaction data:\n
    Transaction ID: {tx_id}\n
    Fraud Probability: {metrics['assessment']['fraud_probability']:.2%}\n
    Model Determination: {metrics['assessment']['model_view'].upper()}\n
    Customer Summary: Total {metrics['customer']['total_past_transactions']} transactions, averaging ₦{metrics['customer']['historical_average_amount']:,} each.\n
    Recent Velocity Flags: {metrics['velocity']['transactions_last_24h']} transaction(s) in last 24h, marked as '{metrics['velocity']['velocity_flag'].upper()}'.\n
    \n
    Provide clear, actionable investigator insights and recommended actions (e.g., Hold Account, Call Customer, Whitelist) in exactly 3 short bullet points.
    """

    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash-lite',
            contents=prompt,
        )
        return response.text
    except Exception as ex:
        return f"Forensic Generation failed: {ex}"
