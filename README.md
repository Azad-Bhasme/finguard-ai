# 🛡️ FinGuard AI

## 🧠 About the Project
**FinGuard AI** is an end-to-end **Payment Fraud Risk, 3-Way Settlement Reconciliation, DataOps Drift Monitoring & Agentic FinCrime Investigation Platform**. Built for enterprise payment and compliance workflows (Mastercard, Wolters Kluwer, Honeywell), it reconciles $11M+ across 3 financial ledgers in milliseconds using **Polars**, detects production feature drift via **SR 11-7 PSI & KS-Tests**, scores imbalanced payment fraud with **LightGBM + exact TreeSHAP reason codes**, and powers a **FinCrime AI Agent** backed by **Policy RAG** and live DuckDB audit marts.

---

## 🚀 Features
- **High-Speed 3-Way Settlement Reconciliation (Polars + DuckDB):** Joins Gateway Authorizations, Bank Settlements, and Processor Fee Logs across **80,000 transactions ($11.32M volume) in ~225 ms**, flagging **2,330 breaks** and **$61,807.48** in direct dollar exposure (missing payouts, short-paid mismatches, fee overcharges, and T+2 SLA breaches).
- **Cost-Optimized Fraud ML & TreeSHAP Explainability:** Trains an out-of-time **LightGBM** fraud detector (**0.9038 ROC-AUC**, **85.0% recall**, **$110,668** fraud dollars protected, **$87,024** net savings) paired with native **TreeSHAP** to generate audit-ready regulatory reason codes for every flagged transaction.
- **DataOps Quality Gate & SR 11-7 Feature Drift Monitor:** Runs automated integrity/SLA checks and monitors baseline vs. current traffic using **Population Stability Index (PSI)** and **KS-Tests**, catching a **+271.6% foreign IP surge (PSI = 0.1503)**.
- **FinCrime AI Agent (Policy RAG + Live Audit SQL):** Retrieves payment network & compliance SOPs (`MC-4837-CNP`, `TREASURY-SLA-T2`, `FEE-AUDIT-240`, `MRM-SR11-7-DRIFT`) and queries live DuckDB tables to draft structured fraud dispute and compliance audit memos.
- **Interactive 4-Tab Dashboard:** Built with **Streamlit & Plotly** featuring high-contrast executive visualizations and real-time break/transaction inspection.

🔺Live App🔻: [https://finguard-aiq.streamlit.app/](https://finguard-aiq.streamlit.app/)

---

## 🏗️ Architecture
```mermaid
graph LR
    A[3-Way Ledgers: Gateway, Bank & Fees] --> B[Polars Recon Engine + DuckDB]
    B --> C[DataOps Gate: SLA Checks + PSI/KS Drift]
    B --> D[LightGBM Fraud ML + Native TreeSHAP]
    C --> E[FinCrime AI Agent: Policy RAG + OpenRouter]
    D --> E
    E --> F[4-Tab Interactive Streamlit Web App]
