"""
Stage 6: FinGuard AI — Payment Fraud Risk, 3-Way Reconciliation & Compliance Copilot.

4-Tab Enterprise FinTech Web Application:
  1. 3-Way Settlement Reconciliation & Leakage Audit (Polars + DuckDB)
  2. Fraud Risk ML & TreeSHAP Regulatory Explainability (LightGBM + SHAP)
  3. DataOps Quality Gate & PSI Feature Drift Monitor (SR 11-7)
  4. Agentic Compliance & Chargeback Copilot (Policy RAG + OpenRouter)
"""

import json
import os
import sys
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow importing Stage 5 Copilot from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.agent.compliance_copilot import ask_compliance_copilot

DB_PATH = "data/finguard.duckdb"

st.set_page_config(
    page_title="FinGuard AI | Fraud, Reconciliation & Compliance",
    page_icon="🛡️",
    layout="wide",
)

# ------------------------------------------------------------------
# High-Contrast Light Fintech Theme (Dark Readable Text Everywhere)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #F4F7FB 0%, #E8F0FA 100%);
        color: #0F172A !important;
    }
    h1, h2, h3, h4, h5, h6, p, li, label, .stMarkdown, .stCaption {
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #E2ECF8;
        border-right: 1px solid #CBD5E1;
    }
    section[data-testid="stSidebar"] * {
        color: #0F172A !important;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.07);
    }
    div[data-testid="stMetricLabel"] * {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] * {
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"] {
        color: #1E293B !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1D4ED8 !important;
    }
    .footer-credit {
        text-align: center;
        color: #1E293B !important;
        font-size: 0.98rem;
        margin-top: 2.5rem;
        padding: 1.1rem 0;
        border-top: 1px solid #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig: go.Figure, title: str, xaxis_title: str = "", yaxis_title: str = "", height: int = 380) -> go.Figure:
    """Apply crisp high-contrast dark text & gridlines to every Plotly chart."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(color="#0F172A", size=16)),
        font=dict(color="#0F172A", size=13),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(color="#0F172A")),
            tickfont=dict(color="#1E293B"),
            gridcolor="#E2E8F0",
            linecolor="#94A3B8",
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(color="#0F172A")),
            tickfont=dict(color="#1E293B"),
            gridcolor="#E2E8F0",
            linecolor="#94A3B8",
        ),
        legend=dict(font=dict(color="#0F172A")),
        coloraxis_colorbar=dict(
            title=dict(font=dict(color="#0F172A")),
            tickfont=dict(color="#1E293B"),
        ),
    )
    return fig


def get_backend_api_key() -> str | None:
    """Safely load OPENROUTER_API_KEY from Streamlit Secrets or env vars."""
    try:
        if "OPENROUTER_API_KEY" in st.secrets:
            return st.secrets["OPENROUTER_API_KEY"]
    except Exception:
        pass
    return os.getenv("OPENROUTER_API_KEY")


def load_json_report(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_warehouse_data():
    con = duckdb.connect(DB_PATH, read_only=True)
    data = {
        "recon_summary": con.execute("SELECT * FROM main.mart_recon_summary ORDER BY dollar_exposure_usd DESC").df(),
        "recon_breaks": con.execute("""
            SELECT txn_id, CAST(auth_timestamp AS VARCHAR) AS auth_timestamp,
                   merchant_category, entry_mode, amount_usd, settled_amount_usd,
                   billed_fee_usd, expected_fee_usd, settlement_lag_days,
                   recon_status, aging_bucket, dollar_exposure_usd
            FROM main.mart_recon_breaks
            ORDER BY dollar_exposure_usd DESC
            LIMIT 500
        """).df(),
        "quality_checks": con.execute("SELECT * FROM main.dataops_quality_checks").df(),
        "drift_metrics": con.execute("SELECT * FROM main.dataops_drift_metrics ORDER BY psi_score DESC").df(),
        "fraud_fi": con.execute("SELECT * FROM main.mart_fraud_feature_importance ORDER BY mean_abs_shap DESC").df(),
        "fraud_flagged": con.execute("""
            SELECT txn_id, CAST(auth_timestamp AS VARCHAR) AS auth_timestamp,
                   card_id, merchant_category, entry_mode, amount_usd,
                   ip_country, fraud_probability, risk_tier, is_fraud, shap_reason_codes
            FROM main.mart_fraud_predictions
            WHERE flagged_fraud = 1
            ORDER BY fraud_probability DESC
            LIMIT 300
        """).df(),
        "daily_drift": con.execute("""
            SELECT
                DATE_TRUNC('day', auth_timestamp) AS txn_day,
                ROUND(AVG(amount_usd), 2) AS avg_amount_usd,
                ROUND(AVG(CASE WHEN ip_country != card_country THEN 100.0 ELSE 0.0 END), 2) AS foreign_ip_pct
            FROM main.fct_reconciliation
            GROUP BY txn_day
            ORDER BY txn_day
        """).df(),
    }
    con.close()
    return data


# ------------------------------------------------------------------
# Header & Sidebar
# ------------------------------------------------------------------
st.title("🛡️ FinGuard AI")
st.caption(
    "Payment Fraud Risk • Polars 3-Way Settlement Reconciliation • PSI/KS DataOps Drift Monitor • TreeSHAP & Agentic Compliance Copilot"
)

if not os.path.exists(DB_PATH):
    st.error("Warehouse not found at `data/finguard.duckdb`. Run Stages 1–4 first.")
    st.stop()

data = load_warehouse_data()
recon_rep = load_json_report("data/recon_summary.json")
fraud_rep = load_json_report("data/fraud_model_report.json")
drift_rep = load_json_report("data/dataops_drift_report.json")
openrouter_key = get_backend_api_key()

with st.sidebar:
    st.header("⚙️ Platform Status")
    st.metric("Polars 3-Way Recon Speed", f"{recon_rep.get('polars_runtime_ms', 0)} ms")
    st.metric("Fraud Model ROC-AUC", f"{fraud_rep.get('roc_auc', 0):.4f}")

    st.divider()
    st.subheader("🤖 Compliance Copilot Engine")
    if openrouter_key:
        st.success("Live OpenRouter + Policy RAG Active")
    else:
        st.info("Grounded Policy RAG Mode Active")

    st.divider()
    st.markdown("**Tech Stack ($0 Open-Source):**")
    st.markdown(
        "- **Recon Engine:** Polars + DuckDB\n"
        "- **DataOps:** PSI & KS-Test Drift (SR 11-7)\n"
        "- **Fraud ML:** Cost-Optimized LightGBM\n"
        "- **Explainability:** Native TreeSHAP\n"
        "- **GenAI:** Policy RAG + OpenRouter"
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "💰 3-Way Reconciliation Audit",
    "🚨 Fraud ML & TreeSHAP",
    "📉 DataOps & PSI Drift",
    "🤖 AI Compliance Copilot",
])

# ==================================================================
# TAB 1: 3-WAY SETTLEMENT RECONCILIATION AUDIT
# ==================================================================
with tab1:
    st.subheader("Polars 3-Way Payment Reconciliation (Gateway vs. Bank vs. Processor Fees)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gross Volume Audited", f"${recon_rep.get('total_gross_volume_usd', 0):,.0f}")
    c2.metric("Direct Dollar Exposure", f"${recon_rep.get('total_dollar_exposure_usd', 0):,.2f}")
    c3.metric("Total Financial Breaks", f"{recon_rep.get('total_break_txns', 0):,}")
    c4.metric("T+2 SLA Breaches", f"{recon_rep.get('sla_breach_count', 0):,}")

    col_r1, col_r2 = st.columns([3, 2])
    with col_r1:
        breaks_only = data["recon_summary"][data["recon_summary"]["recon_status"] != "RECONCILED"]
        fig_brk = px.bar(
            breaks_only,
            x="recon_status",
            y="dollar_exposure_usd",
            color="txn_count",
            text_auto="$.2s",
            color_continuous_scale="Reds",
        )
        fig_brk.update_traces(textfont=dict(color="#0F172A", size=12))
        style_chart(
            fig_brk,
            title="Direct Dollar Leakage / Exposure by Break Type",
            xaxis_title="Reconciliation Break Type",
            yaxis_title="Dollar Exposure ($)",
            height=380,
        )
        st.plotly_chart(fig_brk, width="stretch")

    with col_r2:
        st.markdown("#### Full Ledger Summary")
        st.dataframe(data["recon_summary"], width="stretch", hide_index=True)

    st.markdown("#### Inspect Unreconciled Breaks & Fee Overcharges")
    break_filter = st.selectbox(
        "Filter by Break Type:",
        ["ALL", "MISSING_SETTLEMENT", "AMOUNT_MISMATCH", "FEE_OVERCHARGE", "SLA_DELAY_BREACH"],
    )
    breaks_df = data["recon_breaks"]
    if break_filter != "ALL":
        breaks_df = breaks_df[breaks_df["recon_status"] == break_filter]
    st.dataframe(breaks_df.head(50), width="stretch", hide_index=True)

# ==================================================================
# TAB 2: FRAUD RISK ML & TREESHAP EXPLAINABILITY
# ==================================================================
with tab2:
    st.subheader("Cost-Optimized LightGBM Fraud Detection & Regulatory TreeSHAP Reason Codes")

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("ROC-AUC (Out-of-Time)", f"{fraud_rep.get('roc_auc', 0):.4f}")
    f2.metric("Fraud Recall", f"{fraud_rep.get('recall_pct', 0):.1f}%", delta=f"Thresh: {fraud_rep.get('optimal_threshold')}", delta_color="off")
    f3.metric("Fraud Dollars Protected", f"${fraud_rep.get('dollars_protected_usd', 0):,.2f}")
    f4.metric("Net Financial Savings", f"${fraud_rep.get('net_financial_savings_usd', 0):,.2f}")

    col_f1, col_f2 = st.columns([2, 3])
    with col_f1:
        fig_shap = px.bar(
            data["fraud_fi"].sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="feature_label",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale="Blues",
        )
        style_chart(
            fig_shap,
            title="Global TreeSHAP Risk Drivers (Mean |SHAP|)",
            xaxis_title="Mean |SHAP Impact|",
            yaxis_title="",
            height=400,
        )
        fig_shap.update_layout(showlegend=False)
        st.plotly_chart(fig_shap, width="stretch")

    with col_f2:
        st.markdown("#### Top Flagged High-Risk Payments (With Audit-Ready Reason Codes)")
        st.dataframe(
            data["fraud_flagged"][[
                "txn_id", "amount_usd", "merchant_category", "ip_country",
                "fraud_probability", "shap_reason_codes"
            ]].head(30),
            width="stretch",
            hide_index=True,
        )

# ==================================================================
# TAB 3: DATAOPS QUALITY GATE & PSI FEATURE DRIFT
# ==================================================================
with tab3:
    st.subheader("DataOps Integrity Checks & SR 11-7 Production Feature Drift Monitor")

    d1, d2, d3 = st.columns(3)
    d1.metric("Baseline Window Rows", f"{drift_rep.get('baseline_rows', 0):,}")
    d2.metric("Current Window (Last 15d)", f"{drift_rep.get('current_rows', 0):,}")
    d3.metric("Drifted Features Flagged", f"{drift_rep.get('drifted_features_count', 0)}")

    col_d1, col_d2 = st.columns([2, 3])
    with col_d1:
        st.markdown("#### Automated Ledger Quality & SLA Gate")
        st.dataframe(data["quality_checks"], width="stretch", hide_index=True)

        st.markdown("#### PSI & KS-Test Feature Drift Table")
        st.dataframe(
            data["drift_metrics"][["feature_name", "baseline_mean", "current_mean", "pct_change", "psi_score", "drift_status"]],
            width="stretch",
            hide_index=True,
        )

    with col_d2:
        fig_psi = px.bar(
            data["drift_metrics"],
            x="feature_name",
            y="psi_score",
            color="drift_status",
            color_discrete_map={"STABLE": "#15803D", "MODERATE_DRIFT": "#EA580C", "SEVERE_DRIFT": "#DC2626"},
        )
        fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#EA580C", annotation_text="0.10 Warning", annotation_font_color="#9A3412")
        fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#DC2626", annotation_text="0.25 Severe", annotation_font_color="#991B1B")
        style_chart(
            fig_psi,
            title="Population Stability Index (PSI) by Feature (SR 11-7)",
            xaxis_title="Feature",
            yaxis_title="PSI Score",
            height=320,
        )
        st.plotly_chart(fig_psi, width="stretch")

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=data["daily_drift"]["txn_day"],
            y=data["daily_drift"]["foreign_ip_pct"],
            mode="lines",
            name="Foreign IP Checkout Rate (%)",
            line=dict(color="#DC2626", width=2.5),
        ))
        style_chart(
            fig_trend,
            title="Production Drift Visualized: Daily Foreign IP Rate (%) Surge",
            xaxis_title="Date",
            yaxis_title="Foreign IP %",
            height=290,
        )
        st.plotly_chart(fig_trend, width="stretch")

# ==================================================================
# TAB 4: AGENTIC COMPLIANCE & CHARGEBACK COPILOT
# ==================================================================
with tab4:
    st.subheader("🤖 Agentic Compliance, Fraud Triage & Chargeback Copilot")
    st.write(
        "Ask about any flagged transaction (e.g., `PAY_0066719`), 3-way reconciliation breaks, or PSI feature drift. "
        "The copilot queries live DuckDB tables and retrieves official payment/compliance policies via **Policy RAG**."
    )

    sample_prompts = [
        "Investigate transaction PAY_0066719 for fraud chargeback compliance and summarize any active PSI feature drift risks.",
        "Audit our 3-way reconciliation breaks, fee overcharges, and T+2 SLA breaches with recommended Treasury actions.",
        "Summarize LightGBM fraud model performance, dollars protected, and SR 11-7 model drift governance requirements.",
    ]
    chosen = st.selectbox("Pick a sample compliance/risk request:", sample_prompts)
    user_q = st.text_area("Your Audit / Risk Question:", value=chosen, height=85)

    if st.button("🚀 Run Compliance Copilot", type="primary"):
        with st.spinner("Copilot running Policy RAG & querying live DuckDB audit marts..."):
            memo, trace = ask_compliance_copilot(user_q, api_key=openrouter_key)

        with st.expander(f"🔎 Copilot Tool & Policy RAG Trace ({len(trace)} steps)", expanded=True):
            for i, step in enumerate(trace, 1):
                st.code(f"{i}. {step['tool']}({step['args']})  -->  {step['output_preview']}", language="text")

        st.markdown("---")
        st.markdown(memo)

# ------------------------------------------------------------------
# Footer Credit
# ------------------------------------------------------------------
st.markdown(
    '<div class="footer-credit">Made with ❤️ by <strong>Azad Bhasme</strong> • FinGuard AI</div>',
    unsafe_allow_html=True,
)