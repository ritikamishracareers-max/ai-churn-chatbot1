import os
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from rag_pipeline import build_query_engine

st.set_page_config(
    page_title="AI Customer Churn Intelligence App",
    page_icon="AI",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #1f2a44;
    margin-bottom: 0.2rem;
}
.sub-text {
    color: #5b6475;
    font-size: 16px;
    margin-bottom: 1rem;
}
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background-color: #f8fafc;
    border: 1px solid #e5e7eb;
    padding: 16px;
    border-radius: 14px;
}
.stButton button {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">AI Customer Churn Intelligence App</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-text">Explore churn patterns, ask AI questions, simulate customer risk, and discover retention opportunities.</div>',
    unsafe_allow_html=True
)


@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "data", "churn.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError("CSV is empty. Run generate_dataset.py first.")

    return df


@st.cache_resource
def get_engine(df):
    return build_query_engine(df)


def find_col(df, options):
    lower_map = {col.lower(): col for col in df.columns}
    for opt in options:
        if opt.lower() in lower_map:
            return lower_map[opt.lower()]
    return None


def churn_flag(series):
    return series.astype(str).str.strip().str.lower().isin(["yes", "1", "true", "churn"])


def add_risk_info(df):
    result = df.copy()

    tenure_col = find_col(result, ["tenure", "tenure_months"])
    charges_col = find_col(result, ["MonthlyCharges", "monthly_charges"])
    support_col = find_col(result, ["SupportCalls", "support_calls"])
    contract_col = find_col(result, ["Contract", "contract_type"])

    score = pd.Series(0, index=result.index)

    if tenure_col:
        score += (result[tenure_col] < 12).astype(int) * 30
    if charges_col:
        score += (result[charges_col] > result[charges_col].median()).astype(int) * 25
    if support_col:
        score += (result[support_col] > 5).astype(int) * 25
    if contract_col:
        score += result[contract_col].astype(str).str.lower().eq("month-to-month").astype(int) * 20

    result["risk_score"] = score

    def to_risk_label(value):
        if value >= 60:
            return "High"
        if value >= 35:
            return "Medium"
        return "Low"

    result["Risk"] = result["risk_score"].apply(to_risk_label)
    return result


def apply_filters(df):
    filtered = df.copy()

    contract_col = find_col(filtered, ["Contract", "contract_type"])
    churn_col = find_col(filtered, ["Churn", "churn"])
    gender_col = find_col(filtered, ["gender"])
    internet_col = find_col(filtered, ["InternetService", "internet_service"])

    st.sidebar.header("Filters")

    if contract_col:
        options = ["All"] + sorted(filtered[contract_col].astype(str).dropna().unique().tolist())
        selected = st.sidebar.selectbox("Contract Type", options)
        if selected != "All":
            filtered = filtered[filtered[contract_col].astype(str) == selected]

    if churn_col:
        options = ["All"] + sorted(filtered[churn_col].astype(str).dropna().unique().tolist())
        selected = st.sidebar.selectbox("Churn Status", options)
        if selected != "All":
            filtered = filtered[filtered[churn_col].astype(str) == selected]

    if gender_col:
        options = ["All"] + sorted(filtered[gender_col].astype(str).dropna().unique().tolist())
        selected = st.sidebar.selectbox("Gender", options)
        if selected != "All":
            filtered = filtered[filtered[gender_col].astype(str) == selected]

    if internet_col:
        options = ["All"] + sorted(filtered[internet_col].astype(str).dropna().unique().tolist())
        selected = st.sidebar.selectbox("Internet Service", options)
        if selected != "All":
            filtered = filtered[filtered[internet_col].astype(str) == selected]

    options = ["All", "Low", "Medium", "High"]
    selected = st.sidebar.selectbox("Risk Segment", options)
    if selected != "All":
        filtered = filtered[filtered["Risk"] == selected]

    return filtered


def get_recommendations(df):
    if len(df) == 0:
        return ["No records available for the selected filters."]

    items = []

    churn_col = find_col(df, ["Churn", "churn"])
    contract_col = find_col(df, ["Contract", "contract_type"])
    charges_col = find_col(df, ["MonthlyCharges", "monthly_charges"])
    tenure_col = find_col(df, ["tenure", "tenure_months"])

    if contract_col and churn_col:
        temp = df.copy()
        temp["_churn_flag"] = churn_flag(temp[churn_col])
        contract_summary = temp.groupby(contract_col)["_churn_flag"].mean().sort_values(ascending=False) * 100
        top_contract = contract_summary.index[0]
        top_rate = contract_summary.iloc[0]
        items.append(f"Focus retention offers on `{top_contract}` customers because their churn rate is highest at `{top_rate:.2f}%`.")

    if charges_col:
        high_charge_pct = (df[charges_col] > df[charges_col].median()).mean() * 100
        items.append(f"`{high_charge_pct:.1f}%` of customers are above the median monthly charge. Consider loyalty pricing or bundled offers.")

    if tenure_col:
        short_tenure_pct = (df[tenure_col] < 12).mean() * 100
        items.append(f"`{short_tenure_pct:.1f}%` of customers have tenure below 12 months. Strengthen onboarding and first-year engagement.")

    if "Risk" in df.columns:
        high_risk_pct = (df["Risk"] == "High").mean() * 100
        items.append(f"`{high_risk_pct:.1f}%` of customers are high risk. Launch targeted save campaigns for this segment.")

    return items


raw_df = load_data()
raw_df = add_risk_info(raw_df)
filtered_df = apply_filters(raw_df)

churn_col = find_col(filtered_df, ["Churn", "churn"])
tenure_col = find_col(filtered_df, ["tenure", "tenure_months"])
charges_col = find_col(filtered_df, ["MonthlyCharges", "monthly_charges"])
contract_col = find_col(filtered_df, ["Contract", "contract_type"])
customer_col = find_col(filtered_df, ["customerID", "customer_id"])

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "AI Chat", "Risk Simulator", "Recommendations"])

with tab1:
    st.subheader("Overview Dashboard")

    total_customers = len(filtered_df)
    avg_tenure = filtered_df[tenure_col].mean() if tenure_col and total_customers else 0
    avg_charges = filtered_df[charges_col].mean() if charges_col and total_customers else 0
    churn_rate = churn_flag(filtered_df[churn_col]).mean() * 100 if churn_col and total_customers else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", total_customers)
    c2.metric("Churn Rate", f"{churn_rate:.2f}%")
    c3.metric("Avg Tenure", f"{avg_tenure:.1f}")
    c4.metric("Avg Charges", f"{avg_charges:.2f}")

    left, right = st.columns(2)

    with left:
        st.subheader("Churn Distribution")
        if churn_col and total_customers:
            churn_counts = filtered_df[churn_col].astype(str).value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(churn_counts.index, churn_counts.values, color=["#2E86AB", "#F18F01"])
            ax.set_title("Churn Count")
            ax.set_xlabel("Churn")
            ax.set_ylabel("Customers")
            st.pyplot(fig)
        else:
            st.info("No churn data available for current filters.")

    with right:
        st.subheader("Risk Segmentation")
        if total_customers:
            risk_counts = filtered_df["Risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.bar(risk_counts.index, risk_counts.values, color=["#43aa8b", "#f9c74f", "#f94144"])
            ax2.set_title("Risk Segment Count")
            ax2.set_xlabel("Risk")
            ax2.set_ylabel("Customers")
            st.pyplot(fig2)
        else:
            st.info("No risk data available for current filters.")

    lower_left, lower_right = st.columns(2)

    with lower_left:
        st.subheader("Churn by Contract")
        if contract_col and churn_col and total_customers:
            temp = filtered_df.copy()
            temp["_churn_flag"] = churn_flag(temp[churn_col])
            contract_summary = temp.groupby(contract_col)["_churn_flag"].mean().sort_values(ascending=False) * 100

            fig3, ax3 = plt.subplots(figsize=(6, 4))
            ax3.bar(contract_summary.index.astype(str), contract_summary.values, color="#4CAF50")
            ax3.set_title("Contract-wise Churn Rate")
            ax3.set_xlabel("Contract")
            ax3.set_ylabel("Churn %")
            plt.xticks(rotation=15)
            st.pyplot(fig3)
        else:
            st.info("Contract-wise churn chart not available.")

    with lower_right:
        st.subheader("High Risk Customers")
        preview_cols = [col for col in [customer_col, contract_col, churn_col] if col]
        preview_cols += ["Risk", "risk_score"]
        preview_cols = [col for col in preview_cols if col in filtered_df.columns]

        if total_customers:
            high_risk_df = filtered_df[filtered_df["Risk"] == "High"][preview_cols].head(10)
            st.dataframe(high_risk_df, use_container_width=True)
        else:
            st.info("No records available.")

with tab2:
    st.subheader("Ask AI About Churn")

    try:
        engine = get_engine(raw_df)
        st.success("AI engine loaded successfully")  
    except Exception as e:
        engine = None
        st.error(f"Could not load AI engine: {e}")

    st.write("Sample questions:")

    q1, q2, q3, q4 = st.columns(4)
    if q1.button("What is churn rate?"):
        st.session_state["sample_prompt"] = "What is the churn rate?"
    if q2.button("Likely churn customers"):
        st.session_state["sample_prompt"] = "Which customers are likely to churn?"
    if q3.button("Main churn reasons"):
        st.session_state["sample_prompt"] = "What are the main reasons for churn?"
    if q4.button("Contract impact"):
        st.session_state["sample_prompt"] = "How does contract type affect churn?"

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if len(st.session_state.messages) == 0:
        st.info("Ask a churn-related question to get insights from your dataset.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("sources"):
                with st.expander("Source snippets"):
                    for src in msg["sources"]:
                        st.write(f"- {src}")

    prompt = st.chat_input("Ask: Which customers are likely to churn?")
    if not prompt and st.session_state.get("sample_prompt"):
        prompt = st.session_state.pop("sample_prompt")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing churn data..."):
                if engine is not None:
                    try:
                        raw_response = engine.query(prompt)

                        if isinstance(raw_response, dict):
                            answer = raw_response.get("answer", "")
                            sources = raw_response.get("sources", [])
                        else:
                            answer = str(raw_response)
                            sources = []
                    except Exception as e:
                        answer = f"Query failed: {e}"
                        sources = []
                else:
                    answer = "AI engine not available. Check rag_pipeline.py."
                    sources = []

            st.write(answer)

            if sources:
                with st.expander("Source snippets"):
                    for src in sources:
                        st.write(f"- {src}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

with tab3:
    st.subheader("What-if Risk Simulator")

    tenure_input = st.slider("Tenure (months)", 1, 72, 12)
    charges_input = st.slider("Monthly Charges", 20.0, 150.0, 80.0)
    support_input = st.slider("Support Calls", 0, 10, 3)
    contract_input = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

    risk_score = 0
    if tenure_input < 12:
        risk_score += 30
    if charges_input > 90:
        risk_score += 25
    if support_input > 5:
        risk_score += 25
    if contract_input == "Month-to-month":
        risk_score += 20

    if risk_score >= 60:
        risk_label = "High Risk"
        recommendation = "Offer discount, proactive support, and encourage long-term contract conversion."
    elif risk_score >= 35:
        risk_label = "Medium Risk"
        recommendation = "Promote annual plan and review customer pain points."
    else:
        risk_label = "Low Risk"
        recommendation = "Customer looks stable. Maintain healthy engagement."

    c1, c2 = st.columns(2)
    c1.metric("Risk Score", f"{risk_score}/100")
    c2.metric("Risk Segment", risk_label)

    st.write(f"Recommended Action: {recommendation}")

with tab4:
    st.subheader("Retention Recommendations")

    for item in get_recommendations(filtered_df):
        st.write(f"- {item}")

    st.subheader("Download High Risk Customers")
    high_risk_df = filtered_df[filtered_df["Risk"] == "High"]
    csv_bytes = high_risk_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download High Risk Customers CSV",
        data=csv_bytes,
        file_name="high_risk_customers.csv",
        mime="text/csv"
    )

    st.subheader("Filtered Dataset Preview")
    st.dataframe(filtered_df.head(50), use_container_width=True)

with st.sidebar:
    st.markdown("### Project Info")
    st.write("This app combines analytics, AI Q&A, and churn risk simulation.")
    st.write("Use the filters to explore customer segments and ask targeted questions.")
    if os.getenv("OPENAI_API_KEY"):
        st.success("OpenAI API detected")
    else:
        st.info("OpenAI API not detected. Local/simple AI mode is active.")
