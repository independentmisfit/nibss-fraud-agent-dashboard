"""agent.py: fraud investigation agent (Gemini + three tools + approval gate).

The fraud model needs ALL of a transaction's details (33 raw columns, which the
saved preprocessor turns into 68 model inputs). So every tool works from one full
transaction row, looked up by transaction_id, instead of from amount and channel only.
"""
import datetime
import re

import joblib
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# The Gemini model name that worked in your notebook.
MODEL_NAME = "gemini-3.8-flash"
MAX_ROUNDS = 6
SCORE_THRESHOLD = 0.5

PREPROCESSOR_PATH = "preprocessor.joblib"
MODEL_PATH = "fraud_model.joblib"
DATA_PATH = "demo_transactions_full.csv"


# ---------- Loading (cached: runs once, not on every click) ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(PREPROCESSOR_PATH), joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


preprocessor, model = load_artifacts()
df = load_data()
# The exact raw columns the preprocessor was fitted on (33 of them)
FEATURES = list(preprocessor.feature_names_in_)


def _get_row(transaction_id):
    rows = df[df["transaction_id"].astype(str) == str(transaction_id)]
    if rows.empty:
        raise ValueError(f"Transaction {transaction_id} was not found.")
    return rows.iloc[[0]]


# ---------- Tools ----------
def get_fraud_score(transaction_id: str) -> dict:
    """
    Scores one transaction with the trained XGBoost fraud model, using all of the
    transaction's recorded details. Returns the fraud probability between 0 and 1.
    """
    row = _get_row(transaction_id)
    inputs = preprocessor.transform(row[FEATURES])
    probability = float(model.predict_proba(inputs)[0][1])
    return {
        "transaction_id": str(transaction_id),
        "fraud_probability": round(probability, 4),
        "model_view": "fraud likely" if probability >= SCORE_THRESHOLD else "fraud not likely",
        "threshold_used": SCORE_THRESHOLD,
    }


def get_account_history(transaction_id: str) -> dict:
    """
    Describes the customer's spending history for this transaction: how many
    transactions they have made, their average amount, and how this amount compares.
    """
    r = _get_row(transaction_id).iloc[0]
    average = float(r["amount_mean_total"])
    amount = float(r["amount"])
    return {
        "customer_id": str(r["customer_id"]),
        "total_past_transactions": int(r["tx_count_total"]),
        "average_amount_ngn": round(average, 2),
        "this_amount_ngn": round(amount, 2),
        "times_above_average": round(amount / average, 2) if average > 0 else None,
    }


def check_transaction_velocity(transaction_id: str) -> dict:
    """
    Checks how active the account was in the 24 hours up to this transaction:
    the number of transactions and the total amount spent.
    """
    r = _get_row(transaction_id).iloc[0]
    count_24h = int(r["tx_count_24h"])
    flag = "high" if count_24h >= 3 else ("elevated" if count_24h == 2 else "normal")
    return {
        "transactions_last_24h": count_24h,
        "amount_last_24h_ngn": round(float(r["amount_sum_24h"]), 2),
        "velocity_flag": flag,
    }


tools = [get_fraud_score, get_account_history, check_transaction_velocity]
available_functions = {f.__name__: f for f in tools}


# ---------- Helpers ----------
def parse_decision(text: str):
    """Reads the 'DECISION: ...' line that the prompt asks Gemini to write."""
    match = re.search(r"DECISION:\s*(APPROVE|HOLD FOR REVIEW|ESCALATE)", text.upper())
    return match.group(1) if match else None


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------- The agent loop ----------
def run_fraud_investigation(transaction_id):
    """Investigates one transaction. It only RECOMMENDS: nothing is executed here.

    A fresh log is created for each run, because Streamlit shares module-level
    variables between all visitors.
    """
    client = get_client()
    row = _get_row(transaction_id).iloc[0]
    log = []
    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=(
                f"You are a fraud analyst assistant at a Nigerian bank. Investigate transaction "
                f"{transaction_id} (customer {row['customer_id']}, amount NGN {float(row['amount']):,.0f}, "
                f"channel {row['channel']}).\n"
                f"Call all three tools (get_fraud_score, get_account_history, check_transaction_velocity) "
                f"with this transaction_id, then reply in this exact format:\n"
                f"First line: DECISION: followed by exactly one of APPROVE, HOLD FOR REVIEW, or ESCALATE.\n"
                f"Then a short explanation (under 150 words) that cites the fraud probability and the "
                f"other findings.\n"
                f"Rules: write amounts as NGN 860,000 and never use dollar signs. If any tool returns an "
                f"error, or you do not have a fraud probability, say so clearly and do not choose APPROVE."
            ))],
        )
    ]

    score_ok = False
    tool_errors = []
    fraud_probability = None

    for _ in range(MAX_ROUNDS):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                tools=tools,
                # We run the tools ourselves, so every call and result is logged and shown.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )

        parts = response.candidates[0].content.parts or []
        calls = [p.function_call for p in parts if getattr(p, "function_call", None)]

        if not calls:
            final_text = response.text or ""
            decision = parse_decision(final_text)
            warnings = []

            if not score_ok:
                warnings.append("The fraud model score is missing, so this recommendation is not based on the model.")
            if tool_errors:
                warnings.append("Tool errors: " + "; ".join(tool_errors))
            if decision is None:
                warnings.append("The agent did not give a clear decision.")

            # A missing score, a tool error, or an unclear answer can never be auto-approved.
            if decision is None or (decision == "APPROVE" and warnings):
                decision = "HOLD FOR REVIEW"
            requires_approval = decision != "APPROVE"

            log.append({"step_type": "final_recommendation", "timestamp": _now(), "content": final_text})
            return {
                "decision": decision,
                "text": final_text,
                "fraud_probability": fraud_probability,
                "requires_approval": requires_approval,
                "warnings": warnings,
                "log": log,
            }

        # Gemini's reply must be appended to the conversation unchanged.
        contents.append(response.candidates[0].content)
        result_parts = []

        for call in calls:
            args = dict(call.args)
            entry = {"step_type": "tool_call", "timestamp": _now(), "tool_name": call.name, "tool_input": args}
            try:
                result = available_functions[call.name](**args)
                entry["tool_output"] = result
                if call.name == "get_fraud_score":
                    score_ok = True
                    fraud_probability = result.get("fraud_probability")
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
                entry["tool_output"] = result
                entry["failed"] = True
                tool_errors.append(f"{call.name} failed ({type(e).__name__}: {e})")
            log.append(entry)
            result_parts.append(types.Part(
                function_response=types.FunctionResponse(name=call.name, response=result)
            ))

        contents.append(types.Content(role="user", parts=result_parts))

    log.append({"step_type": "fallback", "timestamp": _now(),
                "content": "Investigation did not conclude within the round limit."})
    return {
        "decision": "HOLD FOR REVIEW",
        "text": "The investigation did not conclude within the round limit.",
        "fraud_probability": fraud_probability,
        "requires_approval": True,
        "warnings": ["The investigation did not conclude."],
        "log": log,
    }
