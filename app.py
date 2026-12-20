import streamlit as st
import pandas as pd
import joblib
from agent import evaluate_transaction_by_id, run_fraud_investigation

st.set_page_config(
    page_title="NIBSS Fraud Intelligence Copilot",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ NIBSS Fraud Intelligence Copilot")
st.subheader("Real-time Transaction Risk Assessment & Copilot Investigation")

# Sidebar lookup configuration
st.sidebar.header("Lookup Settings")
tx_id_input = st.sidebar.text_input("Transaction ID:", value="TXN_C5E64A4DEB30")

# Load preview and available demo transactions list
try:
    df = pd.read_csv("demo_transactions_full.csv")
    st.sidebar.markdown(f"**Loaded {len(df)} transactions.**")

    # Pick-list helper
    selected_from_list = st.sidebar.selectbox(
        "Select an existing ID to auto-fill:",
        options=df['transaction_id'].head(15).tolist()
    )
    if selected_from_list:
        st.sidebar.info(f"Quick-filled ID: {selected_from_list}")
except Exception as e:
    st.sidebar.error(f"Could not load demo transactions list: {e}")

if not tx_id_input and 'selected_from_list' in locals():
    tx_id_input = selected_from_list

if tx_id_input:
    metrics, err = evaluate_transaction_by_id(tx_id_input)
    if err:
        st.error(f"Error evaluating transaction: {err}")
    else:
        # Clean, Single Horizontal Row for the Key Analytical Data Metrics
        st.markdown("### 📊 Quick Analytical Data Metrics")
        cols = st.columns(5)

        with cols[0]:
            st.metric(
                label="Fraud Probability",
                value=f"{metrics['assessment']['fraud_probability'] * 100:.1f}%"
            )
        with cols[1]:
            st.metric(
                label="Model Assessment",
                value=metrics['assessment']['model_view'].upper()
            )
        with cols[2]:
            st.metric(
                label="Age Group",
                value=metrics['customer']['age_group']
            )
        with cols[3]:
            st.metric(
                label="Tx Count (24h)",
                value=metrics['velocity']['transactions_last_24h']
            )
        with cols[4]:
            st.metric(
                label="24h Amount (NGN)",
                value=f"₦{metrics['velocity']['amount_last_24h_ngn']:,}"
            )

        st.markdown("--- ")

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### 🔍 Transaction Profile Details")
            
            # Better non-JSON row layout for customer metrics
            st.markdown("#### 👤 Customer Account Analysis")
            sub_cols1 = st.columns(2)
            sub_cols1[0].write(f"**Customer ID:** `{metrics['customer']['customer_id']}`")
            sub_cols1[1].write(f"**Age Group:** {metrics['customer']['age_group']}")
            
            sub_cols2 = st.columns(2)
            sub_cols2[0].write(f"**Total Past Transactions:** {metrics['customer']['total_past_transactions']}")
            sub_cols2[1].write(f"**Historical Avg Amount:** ₦{metrics['customer']['historical_average_amount']:,}")
            
            st.markdown("#### ⚡ Velocity Flags (24-Hour Window)")
            sub_cols3 = st.columns(2)
            sub_cols3[0].write(f"**Transactions Last 24h:** {metrics['velocity']['transactions_last_24h']}")
            sub_cols3[1].write(f"**Velocity Flag:** `{metrics['velocity']['velocity_flag'].upper()}`")

        with col_right:
            st.markdown("### 🧠 AI Copilot Forensic Analysis")
            if st.button("Run AI Forensic Investigation"):
                with st.spinner("Generating comprehensive investigator report... "):
                    report = run_fraud_investigation(tx_id_input)
                    st.session_state["latest_report"] = report

            if "latest_report" in st.session_state:
                report_text = st.session_state["latest_report"]
                st.info(report_text)

                # Simple text to speech synthesis using Streamlit HTML component
                st.markdown("#### 🔊 Voice Output")
                if st.button("🗣️ Read Forensic Report Out Loud"):
                    js_code = f'''<script>
var msg = new SpeechSynthesisUtterance({repr(report_text)});
msg.rate = 0.95;
window.speechSynthesis.speak(msg);
</script>'''
                    st.components.v1.html(js_code, height=0)
                    st.success("Speaking... (Supported in your desktop/mobile browser system voices)")
