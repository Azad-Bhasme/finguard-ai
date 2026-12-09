"""
Stage 2: High-Speed 3-Way Payment Settlement Reconciliation Engine (Polars + DuckDB).

Joins Gateway Authorizations, Bank Settlements, and Processor Fee Logs in Polars,
detects all 4 financial break types (Missing Settlement, Amount Mismatch, Fee Overcharge,
and T+2 SLA Delay Breach), calculates dollar leakage/exposure, and writes audit marts
to DuckDB (data/finguard.duckdb).
"""

import json
import os
import time
import duckdb
import polars as pl


def run_reconciliation(db_path: str = "data/finguard.duckdb"):
    t0 = time.perf_counter()

    # 1. Read all 3 raw financial ledgers using Polars (Rust-powered, multi-threaded)
    gw = pl.read_csv("data/raw/gateway_authorizations.csv", try_parse_dates=True)
    bank = pl.read_csv("data/raw/bank_settlements.csv", try_parse_dates=True).select(
        ["txn_id", "bank_ref_id", "settlement_timestamp", "settled_amount_usd"]
    )
    fees = pl.read_csv("data/raw/processor_fees.csv").select(
        ["txn_id", "fee_id", "billed_fee_usd", "fee_schedule_code"]
    )

    # 2. Execute 3-Way Left Join (Gateway -> Bank -> Processor Fees)
    recon = (
        gw.join(bank, on="txn_id", how="left")
        .join(fees, on="txn_id", how="left")
        .with_columns(
            [
                # Settlement lag in days
                (
                    (pl.col("settlement_timestamp") - pl.col("auth_timestamp"))
                    .dt.total_seconds()
                    / 86400.0
                )
                .round(2)
                .alias("settlement_lag_days"),
                # Authorized vs. Bank Settled dollar variance
                (pl.col("amount_usd") - pl.col("settled_amount_usd"))
                .round(2)
                .alias("amount_variance_usd"),
                # Contracted expected fee: CNP_ONLINE = 2.4% + $0.30 | In-person = 1.6% + $0.15
                pl.when(pl.col("entry_mode") == "CNP_ONLINE")
                .then((pl.col("amount_usd") * 0.024 + 0.30).round(2))
                .otherwise((pl.col("amount_usd") * 0.016 + 0.15).round(2))
                .alias("expected_fee_usd"),
            ]
        )
        .with_columns(
            [
                # Billed vs. Contracted fee variance (positive = processor overcharge)
                (pl.col("billed_fee_usd") - pl.col("expected_fee_usd"))
                .round(2)
                .alias("fee_variance_usd"),
            ]
        )
        .with_columns(
            [
                # Classify each transaction into a clear Audit / Recon Status
                pl.when(pl.col("bank_ref_id").is_null())
                .then(pl.lit("MISSING_SETTLEMENT"))
                .when(pl.col("amount_variance_usd").abs() > 0.01)
                .then(pl.lit("AMOUNT_MISMATCH"))
                .when(pl.col("fee_variance_usd") > 0.05)
                .then(pl.lit("FEE_OVERCHARGE"))
                .when(pl.col("settlement_lag_days") > 2.0)
                .then(pl.lit("SLA_DELAY_BREACH"))
                .otherwise(pl.lit("RECONCILED"))
                .alias("recon_status"),
                # Settlement Aging Bucket (Treasury Ops standard)
                pl.when(pl.col("bank_ref_id").is_null())
                .then(pl.lit("UNSETTLED"))
                .when(pl.col("settlement_lag_days") <= 2.0)
                .then(pl.lit("T+1_T+2_OK"))
                .when(pl.col("settlement_lag_days") <= 5.0)
                .then(pl.lit("T+3_T+5_WARN"))
                .otherwise(pl.lit("T+6_PLUS_CRITICAL"))
                .alias("aging_bucket"),
            ]
        )
        .with_columns(
            [
                # Quantify exact Dollar Exposure / Leakage per transaction
                pl.when(pl.col("recon_status") == "MISSING_SETTLEMENT")
                .then(pl.col("amount_usd"))
                .when(pl.col("recon_status") == "AMOUNT_MISMATCH")
                .then(pl.col("amount_variance_usd").abs())
                .when(pl.col("recon_status") == "FEE_OVERCHARGE")
                .then(pl.col("fee_variance_usd"))
                .otherwise(pl.lit(0.0))
                .round(2)
                .alias("dollar_exposure_usd")
            ]
        )
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    # 3. Build Audit Summary & Breaks Mart
    breaks = recon.filter(pl.col("recon_status") != "RECONCILED")

    summary = (
        recon.group_by("recon_status")
        .agg(
            [
                pl.len().alias("txn_count"),
                pl.col("amount_usd").sum().round(2).alias("gross_volume_usd"),
                pl.col("dollar_exposure_usd").sum().round(2).alias("dollar_exposure_usd"),
            ]
        )
        .with_columns(
            (pl.col("txn_count") * 100.0 / len(recon)).round(3).alias("pct_of_txns")
        )
        .sort("dollar_exposure_usd", descending=True)
    )

    # 4. Persist Audit Marts directly into DuckDB (zero-copy via Arrow)
    os.makedirs("data", exist_ok=True)
    con = duckdb.connect(db_path)
    con.execute("CREATE OR REPLACE TABLE main.fct_reconciliation AS SELECT * FROM recon")
    con.execute("CREATE OR REPLACE TABLE main.mart_recon_breaks AS SELECT * FROM breaks")
    con.execute("CREATE OR REPLACE TABLE main.mart_recon_summary AS SELECT * FROM summary")
    con.close()

    # Save concise JSON summary for Dashboard & AI Compliance Agent
    total_vol = float(recon["amount_usd"].sum())
    total_exposure = float(breaks["dollar_exposure_usd"].sum())
    sla_breaches = int((recon["recon_status"] == "SLA_DELAY_BREACH").sum())

    report = {
        "total_txns": int(len(recon)),
        "total_gross_volume_usd": round(total_vol, 2),
        "reconciled_txns": int((recon["recon_status"] == "RECONCILED").sum()),
        "total_break_txns": int(len(breaks)),
        "total_dollar_exposure_usd": round(total_exposure, 2),
        "sla_breach_count": sla_breaches,
        "polars_runtime_ms": elapsed_ms,
        "breakdown": summary.to_dicts(),
    }
    with open("data/recon_summary.json", "w") as f:
        json.dump(report, f, indent=2)

    # Print Audit Report
    print("=" * 78)
    print(f"STAGE 2 COMPLETE — POLARS 3-WAY RECONCILIATION AUDIT ({elapsed_ms} ms)")
    print("=" * 78)
    print(f"Total Payment Volume Audited:  ${total_vol:,.2f} ({len(recon):,} txns)")
    print(f"Total Financial Breaks Found:  {len(breaks):,} txns")
    print(f"Direct Dollar Leakage/Risk:    ${total_exposure:,.2f}")
    print("-" * 78)
    print(summary.to_pandas().to_string(index=False))
    print("=" * 78)


if __name__ == "__main__":
    run_reconciliation()
