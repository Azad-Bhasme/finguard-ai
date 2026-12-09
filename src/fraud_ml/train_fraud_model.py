"""
Stage 4: Cost-Optimized LightGBM Fraud Detection + Exact TreeSHAP Reason Codes.

1. Engineers real-time payment risk features (cardholder amount Z-score, 24h velocity,
   foreign IP, CNP online, new device, late-night hour, merchant category).
2. Trains LightGBM on Days 1-75 and evaluates out-of-time on Days 76-90 (drifted window).
3. Optimizes the decision threshold using a financial Cost-Benefit Matrix
   (Chargeback Cost vs. False Decline Friction Cost).
4. Computes exact TreeSHAP contributions natively via LightGBM (`pred_contrib=True`)
   to produce regulatory-compliant Reason Codes for every flagged payment.
5. Saves results to DuckDB (`main.mart_fraud_predictions`, `main.mart_fraud_feature_importance`)
   and `data/fraud_model_report.json`.
"""

import json
import os
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

# Human-readable compliance labels for SHAP Reason Codes
FEATURE_LABELS = {
    "amount_usd": "High transaction amount",
    "amount_zscore": "Unusual spend vs. card history",
    "card_txn_count_24h": "High 24h card velocity",
    "is_foreign_ip": "Foreign IP country mismatch",
    "device_is_new": "New / unrecognized device",
    "is_cnp": "Card-Not-Present (online)",
    "is_late_night": "Late-night transaction (1AM-5AM)",
    "hour_of_day": "Unusual hour of day",
    "is_high_risk_cat": "High-risk merchant category",
    "cat_code": "Merchant category profile",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free chronological payment risk features."""
    df = df.sort_values("auth_timestamp").reset_index(drop=True)
    df["auth_timestamp"] = pd.to_datetime(df["auth_timestamp"])

    df["is_foreign_ip"] = (df["ip_country"] != df["card_country"]).astype(int)
    df["is_cnp"] = (df["entry_mode"] == "CNP_ONLINE").astype(int)
    df["hour_of_day"] = df["auth_timestamp"].dt.hour
    df["is_late_night"] = ((df["hour_of_day"] >= 1) & (df["hour_of_day"] <= 5)).astype(int)
    df["is_high_risk_cat"] = df["merchant_category"].isin(
        ["ELECTRONICS", "DIGITAL_GOODS", "TRAVEL"]
    ).astype(int)
    df["cat_code"] = df["merchant_category"].astype("category").cat.codes

    # Expanding historical mean & std per card (shifted by 1 so current txn never leaks)
    grp = df.groupby("card_id")["amount_usd"]
    hist_mean = grp.transform(lambda s: s.shift(1).expanding().mean())
    hist_std = grp.transform(lambda s: s.shift(1).expanding().std())
    global_mean = df["amount_usd"].mean()
    global_std = df["amount_usd"].std()

    df["amount_zscore"] = (
        (df["amount_usd"] - hist_mean.fillna(global_mean))
        / hist_std.fillna(global_std).replace(0, global_std)
    ).clip(-3, 10).round(2)

    # 24-hour card velocity (how many txns by this card in the prior 24h)
    ts_sec = df["auth_timestamp"].astype("int64") // 10**9
    df["_ts_sec"] = ts_sec
    velocity = np.zeros(len(df), dtype=int)
    for _, idx_group in df.groupby("card_id").groups.items():
        idxs = idx_group.values
        times = ts_sec.values[idxs]
        # Binary search window [t - 86400, t]
        left = np.searchsorted(times, times - 86400, side="left")
        velocity[idxs] = np.arange(len(idxs)) - left

    df["card_txn_count_24h"] = velocity
    df.drop(columns=["_ts_sec"], inplace=True)
    return df


def build_reason_codes(shap_row: np.ndarray, feature_names: list[str], top_k: int = 3) -> str:
    """Turn top positive TreeSHAP contributions into a compliance reason string."""
    # Last column of pred_contrib is the bias/base value; exclude it
    contribs = shap_row[:-1]
    order = np.argsort(contribs)[::-1]
    reasons = []
    for i in order:
        if contribs[i] > 0.10 and len(reasons) < top_k:
            label = FEATURE_LABELS.get(feature_names[i], feature_names[i])
            reasons.append(f"{label} (+{contribs[i]:.2f})")
    return " | ".join(reasons) if reasons else "Low-risk baseline profile"


def train_and_evaluate(db_path: str = "data/finguard.duckdb"):
    con = duckdb.connect(db_path)
    raw_df = con.execute("""
        SELECT
            txn_id, auth_timestamp, card_id, merchant_id, merchant_category,
            entry_mode, amount_usd, card_country, ip_country, device_is_new,
            is_fraud, recon_status, dollar_exposure_usd
        FROM main.fct_reconciliation
    """).df()

    print(f"Engineering payment risk features for {len(raw_df):,} transactions...")
    df = engineer_features(raw_df)

    feature_cols = [
        "amount_usd",
        "amount_zscore",
        "card_txn_count_24h",
        "is_foreign_ip",
        "device_is_new",
        "is_cnp",
        "is_late_night",
        "hour_of_day",
        "is_high_risk_cat",
        "cat_code",
    ]

    # Out-of-time split: Train on Days 1-75, Test on Last 15 Days (realistic production test)
    cutoff_ts = df["auth_timestamp"].max() - pd.Timedelta(days=15)
    train_df = df[df["auth_timestamp"] < cutoff_ts].copy()
    test_df = df[df["auth_timestamp"] >= cutoff_ts].copy()

    X_train, y_train = train_df[feature_cols], train_df["is_fraud"].values
    X_test, y_test = test_df[feature_cols], test_df["is_fraud"].values

    print(f"Training LightGBM on {len(train_df):,} txns (fraud rate: {y_train.mean()*100:.2f}%)...")
    model = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    # Predict calibrated-style fraud probabilities on out-of-time test set
    probs = model.predict_proba(X_test)[:, 1]
    pr_auc = round(float(average_precision_score(y_test, probs)), 4)
    roc_auc = round(float(roc_auc_score(y_test, probs)), 4)

    # ------------------------------------------------------------------
    # Cost-Benefit Threshold Optimization
    # Missed Fraud = amount_usd + $25 chargeback fee | False Decline = $12 friction cost
    # ------------------------------------------------------------------
    amounts_test = test_df["amount_usd"].values
    best_thresh = 0.50
    best_net_savings = -np.inf

    for thresh in np.linspace(0.20, 0.90, 71):
        preds = (probs >= thresh).astype(int)
        caught_fraud_val = np.sum((preds == 1) & (y_test == 1)) * 25.0 + np.sum(
            amounts_test[(preds == 1) & (y_test == 1)]
        )
        false_decline_cost = np.sum((preds == 1) & (y_test == 0)) * 12.0
        net_savings = caught_fraud_val - false_decline_cost
        if net_savings > best_net_savings:
            best_net_savings = net_savings
            best_thresh = round(float(thresh), 2)

    final_preds = (probs >= best_thresh).astype(int)
    tp = int(np.sum((final_preds == 1) & (y_test == 1)))
    fp = int(np.sum((final_preds == 1) & (y_test == 0)))
    fn = int(np.sum((final_preds == 0) & (y_test == 1)))
    tn = int(np.sum((final_preds == 0) & (y_test == 0)))

    precision = round(tp / max(tp + fp, 1) * 100, 2)
    recall = round(tp / max(tp + fn, 1) * 100, 2)
    fpr = round(fp / max(fp + tn, 1) * 100, 3)
    dollars_protected = round(float(np.sum(amounts_test[(final_preds == 1) & (y_test == 1)])), 2)
    dollars_missed = round(float(np.sum(amounts_test[(final_preds == 0) & (y_test == 1)])), 2)

    # ------------------------------------------------------------------
    # Exact TreeSHAP Explanations (Native LightGBM C++ TreeSHAP)
    # ------------------------------------------------------------------
    print("Computing exact TreeSHAP regulatory reason codes...")
    shap_matrix = model.booster_.predict(X_test, pred_contrib=True)

    # Global feature importance (mean |SHAP|)
    mean_abs_shap = np.mean(np.abs(shap_matrix[:, :-1]), axis=0)
    fi_df = pd.DataFrame({
        "feature_name": feature_cols,
        "feature_label": [FEATURE_LABELS[f] for f in feature_cols],
        "mean_abs_shap": np.round(mean_abs_shap, 4),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Build enriched test predictions table with Reason Codes & Risk Tiers
    test_df["fraud_probability"] = np.round(probs, 4)
    test_df["flagged_fraud"] = final_preds
    test_df["risk_tier"] = np.where(
        probs >= best_thresh,
        "HIGH_RISK_BLOCK",
        np.where(probs >= best_thresh * 0.65, "MEDIUM_RISK_REVIEW", "LOW_RISK_APPROVE"),
    )
    test_df["shap_reason_codes"] = [
        build_reason_codes(shap_matrix[i], feature_cols, top_k=3)
        for i in range(len(test_df))
    ]

    # Save to DuckDB & JSON
    con.execute("CREATE OR REPLACE TABLE main.mart_fraud_predictions AS SELECT * FROM test_df")
    con.execute("CREATE OR REPLACE TABLE main.mart_fraud_feature_importance AS SELECT * FROM fi_df")
    con.close()

    report = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_fraud_count": int(y_test.sum()),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "optimal_threshold": best_thresh,
        "precision_pct": precision,
        "recall_pct": recall,
        "false_positive_rate_pct": fpr,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "dollars_protected_usd": dollars_protected,
        "dollars_missed_usd": dollars_missed,
        "net_financial_savings_usd": round(float(best_net_savings), 2),
        "top_shap_features": fi_df.head(5).to_dict(orient="records"),
    }
    os.makedirs("data", exist_ok=True)
    with open("data/fraud_model_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 80)
    print("STAGE 4 COMPLETE — LIGHTGBM FRAUD MODEL + EXACT TREESHAP EXPLAINABILITY")
    print("=" * 80)
    print(f"Out-of-Time Test Set:     {len(test_df):,} txns ({int(y_test.sum())} fraud cases)")
    print(f"ROC-AUC / PR-AUC:         {roc_auc:.4f} / {pr_auc:.4f}")
    print(f"Cost-Optimal Threshold:   {best_thresh:.2f} (Precision: {precision}% | Recall: {recall}% | FPR: {fpr}%)")
    print(f"Fraud Dollars Protected:  ${dollars_protected:,.2f}  |  Net Savings: ${best_net_savings:,.2f}")
    print("-" * 80)
    print("TOP 5 GLOBAL TREESHAP RISK DRIVERS:")
    print(fi_df.head(5).to_string(index=False))
    print("-" * 80)
    print("SAMPLE FLAGGED TRANSACTIONS WITH REGULATORY REASON CODES:")
    sample_flagged = test_df[test_df["flagged_fraud"] == 1][
        ["txn_id", "amount_usd", "fraud_probability", "shap_reason_codes"]
    ].head(5)
    print(sample_flagged.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    train_and_evaluate()
