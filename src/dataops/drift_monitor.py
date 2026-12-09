"""
Stage 3: DataOps Quality Gate & Production Feature Drift Monitor (PSI + KS-Test).

1. Runs automated DataOps integrity & SLA checks on main.fct_reconciliation.
2. Compares Baseline Traffic (Days 1-75) vs. Current Traffic (Last 15 Days)
   using banking-standard Population Stability Index (PSI) and Kolmogorov-Smirnov
   (KS) tests to detect silent feature drift before it degrades the fraud model.
3. Saves results to DuckDB (main.dataops_drift_metrics, main.dataops_quality_checks)
   and data/dataops_drift_report.json.
"""

import json
import os
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_numeric_psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) for a continuous numeric feature."""
    baseline = baseline[~np.isnan(baseline)]
    current = current[~np.isnan(current)]
    if len(baseline) == 0 or len(current) == 0:
        return 0.0

    # Use quantile bin edges from baseline distribution
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(baseline, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts, _ = np.histogram(baseline, bins=edges)
    curr_counts, _ = np.histogram(current, bins=edges)

    base_pct = np.clip(base_counts / len(baseline), 1e-6, 1.0)
    curr_pct = np.clip(curr_counts / len(current), 1e-6, 1.0)

    psi = np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct))
    return round(float(psi), 4)


def calculate_categorical_psi(baseline: pd.Series, current: pd.Series) -> float:
    """Calculate PSI for a categorical or binary feature."""
    categories = sorted(set(baseline.dropna().unique()).union(set(current.dropna().unique())))
    base_dist = baseline.value_counts(normalize=True)
    curr_dist = current.value_counts(normalize=True)

    psi = 0.0
    for cat in categories:
        b = max(float(base_dist.get(cat, 0.0)), 1e-6)
        c = max(float(curr_dist.get(cat, 0.0)), 1e-6)
        psi += (c - b) * np.log(c / b)
    return round(float(psi), 4)


def classify_psi(psi: float) -> str:
    if psi >= 0.25:
        return "SEVERE_DRIFT"
    if psi >= 0.10:
        return "MODERATE_DRIFT"
    return "STABLE"


def run_dataops_monitor(db_path: str = "data/finguard.duckdb"):
    con = duckdb.connect(db_path)

    df = con.execute("""
        SELECT
            txn_id,
            auth_timestamp,
            amount_usd,
            settlement_lag_days,
            merchant_category,
            entry_mode,
            CASE WHEN ip_country != card_country THEN 1 ELSE 0 END AS is_foreign_ip,
            device_is_new,
            recon_status,
            dollar_exposure_usd
        FROM main.fct_reconciliation
    """).df()

    df["auth_timestamp"] = pd.to_datetime(df["auth_timestamp"])

    # ------------------------------------------------------------------
    # 1. Automated DataOps Integrity & SLA Contract Checks
    # ------------------------------------------------------------------
    dup_count = int(df["txn_id"].duplicated().sum())
    invalid_amt = int((df["amount_usd"].isna() | (df["amount_usd"] <= 0)).sum())
    recon_rate = round(float((df["recon_status"] == "RECONCILED").mean() * 100), 2)
    sla_breach_rate = round(float((df["recon_status"] == "SLA_DELAY_BREACH").mean() * 100), 2)

    quality_checks = [
        {
            "check_name": "Unique Transaction IDs",
            "metric_value": f"{dup_count} duplicates",
            "threshold": "0 duplicates",
            "status": "PASS" if dup_count == 0 else "FAIL",
        },
        {
            "check_name": "Strictly Positive Amounts",
            "metric_value": f"{invalid_amt} invalid rows",
            "threshold": "0 invalid rows",
            "status": "PASS" if invalid_amt == 0 else "FAIL",
        },
        {
            "check_name": "3-Way Auto-Reconciliation Rate",
            "metric_value": f"{recon_rate}%",
            "threshold": ">= 98.0%",
            "status": "PASS" if recon_rate >= 98.0 else "WARN",
        },
        {
            "check_name": "T+2 Settlement SLA Breach Rate",
            "metric_value": f"{sla_breach_rate}%",
            "threshold": "<= 1.0%",
            "status": "PASS" if sla_breach_rate <= 1.0 else "WARN",
        },
    ]
    checks_df = pd.DataFrame(quality_checks)

    # ------------------------------------------------------------------
    # 2. Feature Drift Monitoring (Baseline Days 1-75 vs Current Last 15 Days)
    # ------------------------------------------------------------------
    max_ts = df["auth_timestamp"].max()
    cutoff_ts = max_ts - pd.Timedelta(days=15)

    baseline_df = df[df["auth_timestamp"] < cutoff_ts]
    current_df = df[df["auth_timestamp"] >= cutoff_ts]

    drift_rows = []

    # Numeric features (PSI + KS-Test)
    for col in ["amount_usd", "settlement_lag_days"]:
        b_vals = baseline_df[col].dropna().values
        c_vals = current_df[col].dropna().values
        psi = calculate_numeric_psi(b_vals, c_vals)
        ks_stat, ks_pval = ks_2samp(b_vals, c_vals)

        drift_rows.append({
            "feature_name": col,
            "feature_type": "NUMERIC",
            "baseline_mean": round(float(np.mean(b_vals)), 3),
            "current_mean": round(float(np.mean(c_vals)), 3),
            "pct_change": round(((np.mean(c_vals) - np.mean(b_vals)) / np.mean(b_vals)) * 100, 2),
            "psi_score": psi,
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_pval), 6),
            "drift_status": classify_psi(psi),
        })

    # Binary risk features (PSI + Rate Shift)
    for col in ["is_foreign_ip", "device_is_new"]:
        b_rate = float(baseline_df[col].mean())
        c_rate = float(current_df[col].mean())
        psi = calculate_categorical_psi(baseline_df[col], current_df[col])

        drift_rows.append({
            "feature_name": col,
            "feature_type": "BINARY_RATE",
            "baseline_mean": round(b_rate * 100, 2),
            "current_mean": round(c_rate * 100, 2),
            "pct_change": round(((c_rate - b_rate) / max(b_rate, 1e-6)) * 100, 2),
            "psi_score": psi,
            "ks_statistic": None,
            "ks_p_value": None,
            "drift_status": classify_psi(psi),
        })

    # Categorical features (PSI)
    for col in ["entry_mode", "merchant_category"]:
        psi = calculate_categorical_psi(baseline_df[col], current_df[col])
        drift_rows.append({
            "feature_name": col,
            "feature_type": "CATEGORICAL",
            "baseline_mean": None,
            "current_mean": None,
            "pct_change": None,
            "psi_score": psi,
            "ks_statistic": None,
            "ks_p_value": None,
            "drift_status": classify_psi(psi),
        })

    drift_df = pd.DataFrame(drift_rows).sort_values("psi_score", ascending=False).reset_index(drop=True)

    # 3. Persist into DuckDB & JSON
    con.execute("CREATE OR REPLACE TABLE main.dataops_quality_checks AS SELECT * FROM checks_df")
    con.execute("CREATE OR REPLACE TABLE main.dataops_drift_metrics AS SELECT * FROM drift_df")
    con.close()

    report = {
        "baseline_rows": int(len(baseline_df)),
        "current_rows": int(len(current_df)),
        "drift_cutoff_date": str(cutoff_ts)[:10],
        "drifted_features_count": int((drift_df["drift_status"] != "STABLE").sum()),
        "quality_checks": quality_checks,
        "drift_metrics": drift_df.where(pd.notna(drift_df), None).to_dict(orient="records"),
    }
    os.makedirs("data", exist_ok=True)
    with open("data/dataops_drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 82)
    print("STAGE 3 COMPLETE — DATAOPS QUALITY GATE & FEATURE DRIFT MONITOR (PSI + KS-TEST)")
    print("=" * 82)
    print("\n1. AUTOMATED LEDGER QUALITY & SLA CHECKS:")
    print(checks_df.to_string(index=False))

    print(f"\n2. FEATURE DRIFT AUDIT (Baseline: {len(baseline_df):,} rows vs. Last 15 Days: {len(current_df):,} rows):")
    print(
        drift_df[["feature_name", "baseline_mean", "current_mean", "pct_change", "psi_score", "drift_status"]]
        .to_string(index=False)
    )
    print("=" * 82)


if __name__ == "__main__":
    run_dataops_monitor()
