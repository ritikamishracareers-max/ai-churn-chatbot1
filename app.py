import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from multi_agent.orchestrator import MultiAgentOrchestrator
from rag_pipeline import build_query_engine


st.set_page_config(
    page_title="AI Customer Churn Intelligence App",
    page_icon="AI",
    layout="wide",
)

st.markdown(
    """
<style>
:root {
    --bg-soft: #f4f7fb;
    --panel: #ffffff;
    --text-main: #14213d;
    --text-soft: #5f6b7a;
    --border: #dfe7f1;
    --accent: #0f766e;
    --accent-2: #2563eb;
    --danger: #dc2626;
    --warning: #f59e0b;
}

.stApp {
    background:
        radial-gradient(circle at top right, rgba(37, 99, 235, 0.08), transparent 22%),
        linear-gradient(180deg, #f8fbff 0%, #f3f7fb 100%);
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(135deg, #0f172a 0%, #123b66 45%, #0f766e 100%);
    color: white;
    padding: 28px 30px;
    border-radius: 22px;
    margin-bottom: 1.2rem;
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.14);
}

.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
}

.hero-copy {
    font-size: 1rem;
    color: rgba(255, 255, 255, 0.88);
    max-width: 860px;
}

.section-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
}

.mini-card {
    background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 16px 18px;
    min-height: 120px;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.04);
}

.mini-label {
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--text-soft);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.mini-value {
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--text-main);
    margin-top: 0.4rem;
}

.mini-note {
    font-size: 0.9rem;
    color: var(--text-soft);
    margin-top: 0.35rem;
}

.pill-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 0.85rem;
}

.pill {
    padding: 7px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.18);
    font-size: 0.88rem;
}

[data-testid="stMetric"] {
    background-color: #f8fafc;
    border: 1px solid #e5e7eb;
    padding: 16px;
    border-radius: 16px;
}

.stButton button, .stDownloadButton button {
    border-radius: 12px;
    border: 1px solid #d7dfeb;
    font-weight: 600;
}

.recommendation-box {
    background: #f8fbff;
    border-left: 4px solid var(--accent-2);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
}

.source-box {
    background: #fcfdfd;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
    <div class="hero-title">AI Customer Churn Intelligence App</div>
    <div class="hero-copy">
        Analyze churn behavior, surface high-risk customer groups, ask grounded AI questions,
        and turn retention data into business decisions with a cleaner decision-support experience.
    </div>
    <div class="pill-row">
        <div class="pill">Analytics Dashboard</div>
        <div class="pill">AI Churn Q&amp;A</div>
        <div class="pill">Risk Simulation</div>
        <div class="pill">Retention Recommendations</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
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


@st.cache_data
def run_multi_agent_analysis(data_source):
    orchestrator = MultiAgentOrchestrator()
    return orchestrator.run(data_source)


@st.cache_resource
def get_engine(df):
    return build_query_engine(df)


def get_default_data_path():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, "data", "churn.csv")


def find_col(df, options):
    lower_map = {str(col).lower(): col for col in df.columns}
    for opt in options:
        if opt.lower() in lower_map:
            return lower_map[opt.lower()]
    return None


def churn_flag(series):
    return series.astype(str).str.strip().str.lower().isin(["yes", "1", "true", "churn"])


def show_data_error(message):
    st.error(message)
    st.info(
        "Expected a CSV/Excel dataset with churn-related columns such as "
        "`Churn`, `tenure`, `MonthlyCharges`, `Contract`, or similar fields."
    )
    st.stop()


def normalize_response(raw_response):
    if isinstance(raw_response, dict):
        return {
            "answer": raw_response.get("answer", ""),
            "sources": raw_response.get("sources", []),
            "metrics": raw_response.get("metrics", {}),
            "recommendations": raw_response.get("recommendations", []),
        }

    return {
        "answer": str(raw_response),
        "sources": [],
        "metrics": {},
        "recommendations": [],
    }


def add_display_risk_columns(df):
    result = df.copy()
    if "risk_score" not in result.columns:
        result["risk_score"] = 0.0

    if "risk_level" in result.columns:
        result["Risk"] = result["risk_level"].astype(str).str.title()
    elif "Risk" not in result.columns:
        result["Risk"] = "Low"

    return result


def apply_filters(df):
    filtered = df.copy()

    contract_col = find_col(filtered, ["Contract", "contract_type"])
    churn_col = find_col(filtered, ["Churn", "churn", "is_churn", "attrition", "target"])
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
    if selected != "All" and "Risk" in filtered.columns:
        filtered = filtered[filtered["Risk"] == selected]

    return filtered


def get_recommendations(df, analysis_result):
    if len(df) == 0:
        return ["No records available for the selected filters."]

    items = []
    risk_summary = analysis_result["risk_summary"]
    top_drivers = analysis_result["top_drivers"]

    contract_col = find_col(df, ["Contract", "contract_type"])
    churn_col = find_col(df, ["Churn", "churn", "is_churn", "attrition", "target"])
    charges_col = find_col(df, ["MonthlyCharges", "monthly_charges"])
    tenure_col = find_col(df, ["tenure", "tenure_months"])

    if contract_col and churn_col:
        temp = df.copy()
        temp["_churn_flag"] = churn_flag(temp[churn_col])
        contract_summary = temp.groupby(contract_col)["_churn_flag"].mean().sort_values(ascending=False) * 100
        if not contract_summary.empty:
            top_contract = contract_summary.index[0]
            top_rate = contract_summary.iloc[0]
            items.append(
                f"Focus retention offers on `{top_contract}` customers because their churn rate is highest at `{top_rate:.2f}%`."
            )

    if charges_col:
        high_charge_pct = (df[charges_col] > df[charges_col].median()).mean() * 100
        items.append(
            f"`{high_charge_pct:.1f}%` of customers are above the median monthly charge. Consider loyalty pricing or bundled offers."
        )

    if tenure_col:
        short_tenure_pct = (df[tenure_col] < 12).mean() * 100
        items.append(
            f"`{short_tenure_pct:.1f}%` of customers have tenure below 12 months. Strengthen onboarding and first-year engagement."
        )

    high_risk_share = risk_summary.get("high_risk_share")
    if high_risk_share is not None:
        items.append(
            f"`{high_risk_share:.1f}%` of customers are currently tagged as high risk. Launch targeted save campaigns for this segment."
        )

    if top_drivers:
        top_driver = top_drivers[0]
        items.append(
            f"Top churn driver detected is `{top_driver['feature']}` because {top_driver['reason']}."
        )

    return items


def format_number(value, digits=1):
    if value is None or pd.isna(value):
        return "0"
    return f"{value:.{digits}f}"


def render_summary_cards(total_customers, churn_rate, avg_tenure, avg_charges, high_risk_share):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="mini-card">
                <div class="mini-label">Customers</div>
                <div class="mini-value">{total_customers}</div>
                <div class="mini-note">Filtered population in current view</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="mini-card">
                <div class="mini-label">Churn Rate</div>
                <div class="mini-value">{format_number(churn_rate, 2)}%</div>
                <div class="mini-note">Observed churn in current segment</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="mini-card">
                <div class="mini-label">Avg Tenure</div>
                <div class="mini-value">{format_number(avg_tenure, 1)}</div>
                <div class="mini-note">Average customer lifetime in months</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="mini-card">
                <div class="mini-label">High-Risk Share</div>
                <div class="mini-value">{format_number(high_risk_share, 1)}%</div>
                <div class="mini-note">Customers needing immediate attention</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_business_summary(analysis_result):
    summary = analysis_result.get("business_summary", {})
    headline = summary.get("headline")
    driver_summary = summary.get("driver_summary")

    if not headline and not driver_summary:
        return

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Business Summary")
    if headline:
        st.markdown(f"**Executive Snapshot:** {headline}")
    if driver_summary:
        st.write(driver_summary)
    st.markdown("</div>", unsafe_allow_html=True)


def render_recommended_actions(actions):
    if not actions:
        st.info("No additional recommended actions are available.")
        return

    for item in actions:
        st.markdown(f'<div class="recommendation-box">{item}</div>', unsafe_allow_html=True)


def plot_bar_chart(labels, values, colors, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=colors)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    plt.xticks(rotation=15)
    st.pyplot(fig)


def render_ai_response(response):
    st.write(response["answer"])

    if response.get("recommendations"):
        st.markdown("**Recommended Actions**")
        for item in response["recommendations"]:
            st.markdown(f'<div class="recommendation-box">{item}</div>', unsafe_allow_html=True)

    if response.get("sources"):
        with st.expander("Source snippets"):
            for src in response["sources"]:
                st.markdown(f'<div class="source-box">{src}</div>', unsafe_allow_html=True)


uploaded_file = st.sidebar.file_uploader(
    "Upload company dataset",
    type=["csv", "xlsx", "xls"],
    help="Upload a CSV or Excel file to run churn analysis on your own company data.",
)

try:
    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file)
        else:
            raw_df = pd.read_excel(uploaded_file)
        analysis_result = run_multi_agent_analysis(uploaded_file)
        data_source_label = uploaded_file.name
    else:
        raw_df = load_data()
        analysis_result = run_multi_agent_analysis(get_default_data_path())
        data_source_label = "data/churn.csv"
except FileNotFoundError as exc:
    show_data_error(str(exc))
except ValueError as exc:
    show_data_error(f"Dataset validation failed: {exc}")
except Exception as exc:
    show_data_error(f"Could not process the dataset: {exc}")

analyzed_df = add_display_risk_columns(analysis_result["scored_dataset"])
filtered_df = apply_filters(analyzed_df)

churn_col = find_col(filtered_df, ["Churn", "churn", "is_churn", "attrition", "target"])
tenure_col = find_col(filtered_df, ["tenure", "tenure_months"])
charges_col = find_col(filtered_df, ["MonthlyCharges", "monthly_charges"])
contract_col = find_col(filtered_df, ["Contract", "contract_type"])
customer_col = find_col(filtered_df, ["customerID", "customer_id", "customerid"])

total_customers = len(filtered_df)
avg_tenure = filtered_df[tenure_col].mean() if tenure_col and total_customers else 0
avg_charges = filtered_df[charges_col].mean() if charges_col and total_customers else 0
churn_rate = churn_flag(filtered_df[churn_col]).mean() * 100 if churn_col and total_customers else 0
high_risk_share = (
    (filtered_df["Risk"].astype(str).str.lower() == "high").mean() * 100 if total_customers and "Risk" in filtered_df.columns else 0
)
revenue_at_risk = (
    filtered_df.loc[filtered_df["Risk"] == "High", charges_col].sum() if charges_col and "Risk" in filtered_df.columns else 0
)

tab1, tab2, tab3, tab4 = st.tabs(["Executive Overview", "AI Analyst", "Risk Studio", "Retention Ops"])

with tab1:
    st.subheader("Executive Overview")
    render_summary_cards(total_customers, churn_rate, avg_tenure, avg_charges, high_risk_share)
    render_business_summary(analysis_result)

    extra_a, extra_b = st.columns(2)
    with extra_a:
        st.metric("Avg Monthly Charges", f"{avg_charges:.2f}")
    with extra_b:
        st.metric("Revenue At Risk", f"{revenue_at_risk:.2f}")

    profile = analysis_result["dataset_profile"]
    quality_a, quality_b, quality_c = st.columns(3)
    quality_a.metric("Data Quality Score", f"{profile.get('data_quality_score', 0)} / 100")
    quality_b.metric("Missing Cells", profile.get("missing_cells", 0))
    quality_c.metric("Duplicate Rows", profile.get("duplicate_rows", 0))

    left, right = st.columns(2)
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Churn Distribution")
        if churn_col and total_customers:
            churn_counts = filtered_df[churn_col].astype(str).value_counts()
            plot_bar_chart(
                churn_counts.index,
                churn_counts.values,
                ["#2563eb", "#f97316"],
                "Churn Count",
                "Churn",
                "Customers",
            )
        else:
            st.info("No churn data available for current filters.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Risk Segmentation")
        if total_customers:
            risk_counts = filtered_df["Risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
            plot_bar_chart(
                risk_counts.index,
                risk_counts.values,
                ["#22c55e", "#f59e0b", "#ef4444"],
                "Risk Segment Count",
                "Risk",
                "Customers",
            )
        else:
            st.info("No risk data available for current filters.")
        st.markdown("</div>", unsafe_allow_html=True)

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Contract Exposure")
        if contract_col and churn_col and total_customers:
            temp = filtered_df.copy()
            temp["_churn_flag"] = churn_flag(temp[churn_col])
            contract_summary = temp.groupby(contract_col)["_churn_flag"].mean().sort_values(ascending=False) * 100
            plot_bar_chart(
                contract_summary.index.astype(str),
                contract_summary.values,
                "#0f766e",
                "Contract-wise Churn Rate",
                "Contract",
                "Churn %",
            )
        else:
            st.info("Contract-wise churn chart not available.")
        st.markdown("</div>", unsafe_allow_html=True)

    with lower_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("High-Risk Customer Watchlist")
        preview_cols = [col for col in [customer_col, contract_col, churn_col] if col]
        preview_cols += ["Risk", "risk_score"]
        preview_cols = [col for col in preview_cols if col in filtered_df.columns]

        if total_customers:
            high_risk_df = filtered_df[filtered_df["Risk"] == "High"][preview_cols].head(10)
            st.dataframe(high_risk_df, use_container_width=True, hide_index=True)
        else:
            st.info("No records available.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("AI-Derived Insights")
    if analysis_result["insights"]:
        for insight in analysis_result["insights"]:
            st.write(f"- {insight}")
    else:
        st.info("No insights were returned from the orchestrator.")
    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.subheader("AI Analyst")
    st.caption("Ask grounded questions about churn patterns, risky cohorts, pricing, tenure, and contracts.")

    try:
        engine = get_engine(raw_df)
        st.success("AI engine loaded successfully")
    except Exception as exc:
        engine = None
        st.error(f"Could not load AI engine: {exc}")

    sample_col_1, sample_col_2, sample_col_3, sample_col_4 = st.columns(4)
    if sample_col_1.button("Overall churn rate"):
        st.session_state["sample_prompt"] = "What is the churn rate?"
    if sample_col_2.button("High-risk customers"):
        st.session_state["sample_prompt"] = "Which customers are likely to churn?"
    if sample_col_3.button("Top churn drivers"):
        st.session_state["sample_prompt"] = "What are the main reasons for churn?"
    if sample_col_4.button("Contract impact"):
        st.session_state["sample_prompt"] = "How does contract type affect churn?"

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if len(st.session_state.messages) == 0:
        st.info("Ask a churn-related question to get insights from your dataset.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            render_ai_response(msg)

    prompt = st.chat_input("Ask a question about churn behavior, high-risk cohorts, pricing, or tenure.")
    if not prompt and st.session_state.get("sample_prompt"):
        prompt = st.session_state.pop("sample_prompt")

    if prompt:
        user_message = {"role": "user", "answer": prompt, "sources": [], "recommendations": [], "metrics": {}}
        st.session_state.messages.append(user_message)

        with st.chat_message("user"):
            render_ai_response(user_message)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing churn data..."):
                if engine is not None:
                    try:
                        response = normalize_response(engine.query(prompt))
                    except Exception as exc:
                        response = {
                            "answer": f"Query failed: {exc}",
                            "sources": [],
                            "metrics": {},
                            "recommendations": [],
                        }
                else:
                    response = {
                        "answer": "AI engine not available. Check rag_pipeline.py.",
                        "sources": [],
                        "metrics": {},
                        "recommendations": [],
                    }

            render_ai_response(response)

        st.session_state.messages.append({"role": "assistant", **response})

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

with tab3:
    st.subheader("Risk Studio")
    st.caption("Simulate customer scenarios and estimate a risk segment for retention planning.")

    controls, result = st.columns([1.2, 1])
    with controls:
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

    with result:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.metric("Risk Score", f"{risk_score}/100")
        st.metric("Risk Segment", risk_label)
        st.markdown("**Recommended Action**")
        st.write(recommendation)
        st.markdown("</div>", unsafe_allow_html=True)

with tab4:
    st.subheader("Retention Ops")
    st.caption("Turn churn insights into actions, customer lists, and operational decisions.")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Retention Recommendations")
        for item in get_recommendations(filtered_df, analysis_result):
            st.markdown(f'<div class="recommendation-box">{item}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Top Churn Drivers")
        if analysis_result["top_drivers"]:
            drivers_df = pd.DataFrame(analysis_result["top_drivers"])
            st.dataframe(drivers_df, use_container_width=True, hide_index=True)
            driver_summary = analysis_result.get("driver_summary")
            if driver_summary:
                st.markdown("**Driver Summary**")
                st.write(driver_summary)
        else:
            st.info("No strong churn drivers could be inferred from the current dataset.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Recommended Actions")
    render_recommended_actions(analysis_result.get("recommended_actions", []))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("High-Risk Export")
    high_risk_df = filtered_df[filtered_df["Risk"] == "High"]
    csv_bytes = high_risk_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download High Risk Customers CSV",
        data=csv_bytes,
        file_name="high_risk_customers.csv",
        mime="text/csv",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Filtered Dataset Preview")
    st.dataframe(filtered_df.head(50), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Workspace")
    st.write("This app combines analytics, AI Q&A, multi-agent analysis, and risk simulation.")
    st.write("Use filters to explore segments and ask the AI analyst focused business questions.")
    st.write(f"Current dataset: `{data_source_label}`")
    st.write(f"Rows: {profile['row_count']} | Columns: {profile['column_count']}")
    st.write(f"Data quality score: `{profile.get('data_quality_score', 0)}`")
    if os.getenv("OPENAI_API_KEY"):
        st.success("OpenAI API detected")
    else:
        st.info("OpenAI API not detected. Local analytics mode is active.")
