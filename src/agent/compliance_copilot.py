"""
Stage 5: Agentic Compliance, Fraud Triage & Dispute Copilot (Policy RAG + OpenRouter).

Combines:
  1. Policy RAG (TF-IDF Cosine Retrieval) over Payment Network, Treasury & Model Risk SOPs
  2. Live DuckDB Investigation Tools:
       - lookup_transaction(txn_id)   -> Full Fraud, TreeSHAP & 3-Way Recon audit for a txn
       - get_fraud_risk_summary()     -> Model KPIs + top high-risk blocked transactions
       - get_recon_audit_summary()    -> 3-Way settlement breaks & dollar leakage summary
       - get_dataops_drift_audit()    -> PSI/KS drift alerts & SLA quality checks
  3. OpenRouter Free LLM Synthesis (with automatic grounded fallback)
"""

import json
import os
import re
import duckdb
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = "data/finguard.duckdb"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

FREE_MODELS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
]

# ======================================================================
# 1. COMPLIANCE & PAYMENT DISPUTE POLICY KNOWLEDGE BASE (POLICY RAG)
# ======================================================================

POLICY_DOCS = [
    {
        "policy_id": "MC-4837-CNP",
        "title": "Mastercard Reason Code 4837 — No Cardholder Authorization (CNP Fraud)",
        "text": (
            "Applies to Card-Not-Present (CNP_ONLINE) transactions flagged with high fraud probability, "
            "foreign IP country mismatch, new/unrecognized device, or late-night high-ticket bursts. "
            "Action: Place temporary authorization hold, trigger 3DS2 step-up verification or cardholder SMS, "
            "and attach TreeSHAP reason codes to the compliance audit trail before filing chargeback representment."
        ),
    },
    {
        "policy_id": "TREASURY-SLA-T2",
        "title": "Treasury Settlement Reconciliation Policy — T+2 SLA & Missing Payouts",
        "text": (
            "All authorized card transactions must settle in the acquiring bank ledger within T+2 business days. "
            "Any MISSING_SETTLEMENT (gateway dropout with no bank_ref_id) is classified as Tier-1 Direct Dollar Exposure "
            "and requires immediate acquirer escalation within 24 hours. T+4 to T+7 delays constitute SLA_DELAY_BREACH "
            "and trigger automated aging bucket review."
        ),
    },
    {
        "policy_id": "FEE-AUDIT-240",
        "title": "Interchange & Processor Fee Audit Policy (CNP 2.4%+$0.30 / CP 1.6%+$0.15)",
        "text": (
            "Contracted processor rates are 2.40% + $0.30 for CNP_ONLINE and 1.60% + $0.15 for in-person CHIP/CONTACTLESS. "
            "Any billed fee exceeding contracted rate by >$0.05 is logged as FEE_OVERCHARGE. Finance Ops must batch "
            "all overcharged fee_ids monthly and issue a formal fee-rebate recovery claim to the payment processor."
        ),
    },
    {
        "policy_id": "RECON-AMT-VAR",
        "title": "Short-Paid Settlement & FX Variance Dispute SOP",
        "text": (
            "When bank settled_amount_usd is lower than gateway amount_usd by more than $0.01 (AMOUNT_MISMATCH), "
            "Treasury Ops must verify whether hidden FX conversion spreads or partial captures occurred, "
            "log the exact dollar variance in the audit mart, and open a short-pay settlement dispute ticket."
        ),
    },
    {
        "policy_id": "MRM-SR11-7-DRIFT",
        "title": "Model Risk Management (SR 11-7) — PSI Feature Drift & Retraining Governance",
        "text": (
            "In regulated financial ML, Population Stability Index (PSI) is monitored continuously across baseline vs. "
            "current traffic. PSI < 0.10 is STABLE; 0.10 <= PSI < 0.25 is MODERATE_DRIFT (requires DataOps investigation "
            "and shadow validation); PSI >= 0.25 is SEVERE_DRIFT (mandatory model recalibration and risk committee sign-off)."
        ),
    },
]


def retrieve_compliance_policies(query: str, top_k: int = 3) -> list[dict]:
    """Policy RAG: Retrieve top matching compliance & dispute SOPs via TF-IDF cosine similarity."""
    corpus = [f"{p['title']} {p['text']}" for p in POLICY_DOCS]
    vec = TfidfVectorizer(stop_words="english")
    matrix = vec.fit_transform(corpus + [query])
    sims = cosine_similarity(matrix[-1:], matrix[:-1])[0]
    top_idx = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in top_idx:
        doc = POLICY_DOCS[int(idx)]
        results.append({
            "policy_id": doc["policy_id"],
            "title": doc["title"],
            "relevance_score": round(float(sims[idx]), 3),
            "guidance": doc["text"],
        })
    return results


# ======================================================================
# 2. LIVE DUCKDB INVESTIGATION TOOLS
# ======================================================================

def lookup_transaction(txn_id: str) -> dict:
    """Inspect a specific transaction across Fraud ML, TreeSHAP, and 3-Way Reconciliation."""
    txn_id = txn_id.upper().strip()
    con = duckdb.connect(DB_PATH, read_only=True)

    recon_df = con.execute("""
        SELECT txn_id, CAST(auth_timestamp AS VARCHAR) AS auth_timestamp, card_id,
               merchant_id, merchant_category, entry_mode, amount_usd, settled_amount_usd,
               billed_fee_usd, expected_fee_usd, settlement_lag_days, recon_status,
               aging_bucket, dollar_exposure_usd, card_country, ip_country, device_is_new
        FROM main.fct_reconciliation
        WHERE txn_id = ?
    """, [txn_id]).df()

    fraud_df = con.execute("""
        SELECT txn_id, fraud_probability, flagged_fraud, risk_tier,
               amount_zscore, card_txn_count_24h, shap_reason_codes
        FROM main.mart_fraud_predictions
        WHERE txn_id = ?
    """, [txn_id]).df()
    con.close()

    if recon_df.empty:
        return {"error": f"Transaction '{txn_id}' not found in warehouse."}

    record = recon_df.iloc[0].to_dict()
    if not fraud_df.empty:
        record["fraud_audit"] = fraud_df.iloc[0].to_dict()
    else:
        record["fraud_audit"] = "Transaction is in training baseline window (no out-of-time score)."
    return record


def get_fraud_risk_summary() -> dict:
    """Fetch fraud model performance KPIs and top flagged high-risk cases."""
    summary = {}
    if os.path.exists("data/fraud_model_report.json"):
        with open("data/fraud_model_report.json", "r") as f:
            summary = json.load(f)

    con = duckdb.connect(DB_PATH, read_only=True)
    top_cases = con.execute("""
        SELECT txn_id, card_id, merchant_category, entry_mode, amount_usd,
               ip_country, fraud_probability, risk_tier, shap_reason_codes
        FROM main.mart_fraud_predictions
        WHERE flagged_fraud = 1
        ORDER BY fraud_probability DESC
        LIMIT 5
    """).df()
    con.close()
    summary["top_flagged_cases"] = top_cases.to_dict(orient="records")
    return summary


def get_recon_audit_summary() -> dict:
    """Fetch 3-way reconciliation summary and top dollar-exposure breaks."""
    summary = {}
    if os.path.exists("data/recon_summary.json"):
        with open("data/recon_summary.json", "r") as f:
            summary = json.load(f)

    con = duckdb.connect(DB_PATH, read_only=True)
    top_breaks = con.execute("""
        SELECT txn_id, merchant_category, amount_usd, settled_amount_usd,
               billed_fee_usd, expected_fee_usd, recon_status, dollar_exposure_usd
        FROM main.mart_recon_breaks
        ORDER BY dollar_exposure_usd DESC
        LIMIT 5
    """).df()
    con.close()
    summary["top_dollar_breaks"] = top_breaks.to_dict(orient="records")
    return summary


def get_dataops_drift_audit() -> dict:
    """Fetch DataOps quality checks and PSI/KS feature drift alerts."""
    if os.path.exists("data/dataops_drift_report.json"):
        with open("data/dataops_drift_report.json", "r") as f:
            return json.load(f)
    return {"error": "DataOps drift report not found."}


# ======================================================================
# 3. OPENROUTER SYNTHESIS + GROUNDED COMPLIANCE FALLBACK
# ======================================================================

def _call_openrouter(question: str, evidence: dict, api_key: str) -> tuple[str, str]:
    system_prompt = (
        "You are FinGuard AI, a senior Payment Risk, Treasury Reconciliation & Compliance Copilot "
        "(built for Mastercard / Wolters Kluwer / Honeywell standards). "
        "Using ONLY the verified DuckDB warehouse evidence and retrieved Compliance Policies below, "
        "write a crisp, audit-ready Markdown report containing:\n"
        "1. **Executive Risk / Audit Summary** (2-3 punchy sentences)\n"
        "2. **Evidence & TreeSHAP / Ledger Breakdown** (exact transaction IDs, dollar amounts, PSI/SHAP values)\n"
        "3. **Applicable Policies Cited** (cite exact policy IDs like `MC-4837-CNP`, `TREASURY-SLA-T2`, `MRM-SR11-7-DRIFT`)\n"
        "4. **Recommended Operational Action** (clear next steps for Risk Ops or Treasury Ops)\n"
        "Never fabricate numbers or transaction IDs."
    )

    user_prompt = (
        f"ANALYST REQUEST:\n{question}\n\n"
        f"VERIFIED WAREHOUSE EVIDENCE & RETRIEVED POLICIES (JSON):\n"
        f"{json.dumps(evidence, indent=2, default=str)}"
    )

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://finguard-ai.streamlit.app",
        "X-Title": "FinGuard AI",
    }

    last_err = None
    for model_name in FREE_MODELS:
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 950,
        }
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=35)
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip(), data.get("model", model_name)
            last_err = f"{model_name} -> HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            last_err = f"{model_name} -> {e}"

    raise RuntimeError(last_err or "OpenRouter request failed.")


def _format_grounded_fallback(question: str, evidence: dict) -> str:
    lines = [
        "### FinGuard AI — Compliance & Risk Audit Memo",
        f"**Request:** _{question}_\n",
    ]

    if "transaction_detail" in evidence:
        t = evidence["transaction_detail"]
        fa = t.get("fraud_audit", {})
        lines.append(f"#### Transaction Audit: `{t.get('txn_id')}`")
        lines.append(
            f"- **Payment:** ${t.get('amount_usd')} ({t.get('merchant_category')}, {t.get('entry_mode')}) | "
            f"Card Country: `{t.get('card_country')}` vs IP: `{t.get('ip_country')}`"
        )
        lines.append(
            f"- **3-Way Reconciliation:** Status = **{t.get('recon_status')}** | "
            f"Dollar Exposure = **${t.get('dollar_exposure_usd', 0):,.2f}**"
        )
        if isinstance(fa, dict):
            lines.append(
                f"- **Fraud Risk Score:** **{fa.get('fraud_probability', 0)*100:.1f}%** ({fa.get('risk_tier')})"
            )
            lines.append(f"- **TreeSHAP Reason Codes:** `{fa.get('shap_reason_codes')}`\n")

    if "recon_summary" in evidence:
        r = evidence["recon_summary"]
        lines.append("#### 3-Way Settlement Reconciliation Audit")
        lines.append(
            f"- Audited **${r.get('total_gross_volume_usd', 0):,.2f}** across **{r.get('total_txns', 0):,}** transactions "
            f"in **{r.get('polars_runtime_ms')} ms**."
        )
        lines.append(
            f"- Flagged **{r.get('total_break_txns', 0):,}** breaks totaling **${r.get('total_dollar_exposure_usd', 0):,.2f}** "
            f"in direct dollar exposure/leakage and **{r.get('sla_breach_count', 0):,}** T+2 SLA breaches.\n"
        )

    if "fraud_summary" in evidence:
        f = evidence["fraud_summary"]
        lines.append("#### Fraud Risk Model Performance")
        lines.append(
            f"- **ROC-AUC:** {f.get('roc_auc')} | **PR-AUC:** {f.get('pr_auc')} | "
            f"**Recall:** {f.get('recall_pct')}% | **Fraud Dollars Protected:** **${f.get('dollars_protected_usd', 0):,.2f}**\n"
        )

    if "drift_audit" in evidence:
        d = evidence["drift_audit"]
        drifted = [m for m in d.get("drift_metrics", []) if m.get("drift_status") != "STABLE"]
        lines.append("#### DataOps Feature Drift Audit (SR 11-7)")
        for m in drifted:
            lines.append(
                f"- **{m['feature_name']}:** PSI = **{m['psi_score']}** (`{m['drift_status']}`) — "
                f"shifted from {m['baseline_mean']}% to {m['current_mean']}% (**+{m['pct_change']}%**)."
            )
        lines.append("")

    policies = evidence.get("retrieved_policies", [])
    if policies:
        lines.append("#### Applicable Policies Cited (Policy RAG)")
        for p in policies:
            lines.append(f"- **`{p['policy_id']}` — {p['title']}:** {p['guidance']}")

    return "\n".join(lines)


def ask_compliance_copilot(question: str, api_key: str | None = None) -> tuple[str, list[dict]]:
    """Main entry point used by both CLI and Streamlit UI."""
    q_lower = question.lower()
    tool_trace = []
    evidence = {}

    # 1. Always retrieve relevant Compliance / Dispute SOPs via Policy RAG
    policies = retrieve_compliance_policies(question, top_k=3)
    evidence["retrieved_policies"] = policies
    tool_trace.append({
        "tool": "retrieve_compliance_policies (Policy RAG)",
        "args": {"top_k": 3},
        "output_preview": ", ".join(p["policy_id"] for p in policies),
    })

    # 2. Check if user referenced a specific transaction ID (e.g., PAY_0066719)
    txn_match = re.search(r"\bPAY_\d{7}\b", question.upper())
    if txn_match:
        tid = txn_match.group(0)
        txn_detail = lookup_transaction(tid)
        evidence["transaction_detail"] = txn_detail
        tool_trace.append({
            "tool": "lookup_transaction",
            "args": {"txn_id": tid},
            "output_preview": f"Status: {txn_detail.get('recon_status')} | Amount: ${txn_detail.get('amount_usd')}",
        })

    # 3. Route to relevant warehouse audit tools based on intent
    if any(k in q_lower for k in ("recon", "settle", "fee", "overcharge", "missing", "leakage", "sla", "break")) or not txn_match:
        recon = get_recon_audit_summary()
        evidence["recon_summary"] = recon
        tool_trace.append({
            "tool": "get_recon_audit_summary",
            "args": {},
            "output_preview": f"Exposure: ${recon.get('total_dollar_exposure_usd', 0):,.2f} across {recon.get('total_break_txns', 0)} breaks",
        })

    if any(k in q_lower for k in ("fraud", "shap", "block", "chargeback", "risk", "reason", "dispute")) or not txn_match:
        fraud = get_fraud_risk_summary()
        evidence["fraud_summary"] = fraud
        tool_trace.append({
            "tool": "get_fraud_risk_summary",
            "args": {},
            "output_preview": f"ROC-AUC: {fraud.get('roc_auc')} | Protected: ${fraud.get('dollars_protected_usd', 0):,.2f}",
        })

    if any(k in q_lower for k in ("drift", "psi", "dataops", "foreign", "monitor", "model risk", "sr 11-7")) or not txn_match:
        drift = get_dataops_drift_audit()
        evidence["drift_audit"] = drift
        tool_trace.append({
            "tool": "get_dataops_drift_audit",
            "args": {},
            "output_preview": f"Drifted features: {drift.get('drifted_features_count', 0)}",
        })

    # 4. Synthesize via OpenRouter Free LLM (with automatic grounded fallback)
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if key:
        try:
            memo, used_model = _call_openrouter(question, evidence, key)
            tool_trace.append({
                "tool": "openrouter_compliance_synthesis",
                "args": {"model": used_model},
                "output_preview": "Drafted policy-grounded audit & dispute memo",
            })
            return memo, tool_trace
        except Exception as e:
            fallback = _format_grounded_fallback(question, evidence)
            return f"_Note: OpenRouter fallback triggered ({e}). Showing verified audit memo:_\n\n{fallback}", tool_trace

    return _format_grounded_fallback(question, evidence), tool_trace


if __name__ == "__main__":
    sample_q = "Investigate transaction PAY_0066719 for fraud chargeback compliance and summarize any active PSI feature drift risks."
    print("Running FinGuard AI Compliance Copilot...\n")
    memo, trace = ask_compliance_copilot(sample_q)
    print("TOOLS CALLED BY COPILOT:")
    for step in trace:
        print(f"  -> {step['tool']}({step['args']}) => {step['output_preview']}")
    print("\n" + "=" * 78)
    print(memo)
    print("=" * 78)
