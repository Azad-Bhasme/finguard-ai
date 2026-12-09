"""
Stage 1.2: Realistic 3-Way Payment Ledgers & Fraud Data Generator for FinGuard AI.

Generates 80,000 payment transactions across 90 days (Jan–Mar 2026) and outputs
3 separate financial system files into data/raw/:
  1. gateway_authorizations.csv  (card checkouts + realistic ~1% imbalanced fraud)
  2. bank_settlements.csv        (acquiring bank payouts + missing/delayed/short-paid breaks)
  3. processor_fees.csv          (interchange fee logs + hidden fee overcharges)

Also injects a realistic production feature drift in the last 15 days for Stage 3 DataOps.
"""

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

CATEGORIES = [
    ("GROCERY", 52.0, 0.24),
    ("RESTAURANT", 34.0, 0.20),
    ("E_COMMERCE", 85.0, 0.24),
    ("ELECTRONICS", 260.0, 0.12),
    ("DIGITAL_GOODS", 48.0, 0.10),
    ("TRAVEL", 340.0, 0.10),
]

FOREIGN_COUNTRIES = ["GB", "DE", "NG", "RU", "BR", "SG", "MX"]


def generate_ledgers(n_txns: int = 80_000):
    print(f"Generating {n_txns:,} payment transactions across 3 financial ledgers...")

    # 1. Timestamps across 90 days (Baseline: days 0-74 | Current/Drifted: days 75-89)
    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    day_offsets = RNG.integers(0, 90, size=n_txns)
    sec_offsets = RNG.integers(0, 86400, size=n_txns)
    auth_timestamps = start_ts + pd.to_timedelta(day_offsets, unit="D") + pd.to_timedelta(sec_offsets, unit="s")

    is_drift_window = day_offsets >= 75

    # 2. Cardholders (4,500 active cards) & Merchant Categories
    card_nums = RNG.integers(1, 4501, size=n_txns)
    card_ids = np.array([f"CARD_{c:05d}" for c in card_nums])

    cat_names = [c[0] for c in CATEGORIES]
    cat_means = {c[0]: c[1] for c in CATEGORIES}
    cat_probs = [c[2] for c in CATEGORIES]
    merchant_category = RNG.choice(cat_names, size=n_txns, p=cat_probs)
    merchant_ids = np.array([f"MCH_{m:04d}" for m in RNG.integers(100, 950, size=n_txns)])

    # Entry mode (Card-Not-Present online vs in-person Chip/Contactless)
    cnp_prob = np.where(np.isin(merchant_category, ["E_COMMERCE", "DIGITAL_GOODS", "TRAVEL"]), 0.88, 0.22)
    is_cnp = RNG.random(n_txns) < cnp_prob
    entry_mode = np.where(
        is_cnp,
        "CNP_ONLINE",
        RNG.choice(["CHIP", "CONTACTLESS"], size=n_txns, p=[0.6, 0.4]),
    )

    # 3. Transaction Amounts (lognormal by category + +24% upward drift in last 15 days)
    base_means = np.array([cat_means[c] for c in merchant_category])
    amounts = RNG.lognormal(mean=np.log(base_means), sigma=0.65)
    amounts = np.where(is_drift_window, amounts * 1.24, amounts)
    amounts = np.round(np.clip(amounts, 3.00, 4800.00), 2)

    # 4. Geo & Device Risk Signals (foreign IP surges during last 15-day drift window)
    card_country = np.full(n_txns, "US")
    foreign_prob = np.where(is_drift_window, 0.14, 0.04)
    is_foreign_ip = RNG.random(n_txns) < foreign_prob
    ip_country = np.where(is_foreign_ip, RNG.choice(FOREIGN_COUNTRIES, size=n_txns), "US")

    new_device_prob = np.where(is_cnp, 0.14, 0.02)
    device_is_new = (RNG.random(n_txns) < new_device_prob).astype(int)

    # 5. Realistic Imbalanced Fraud Labels (~1.0% fraud driven by genuine risk patterns)
    hour_of_day = auth_timestamps.hour.values
    is_late_night = ((hour_of_day >= 1) & (hour_of_day <= 5)).astype(int)
    high_risk_cat = np.isin(merchant_category, ["ELECTRONICS", "DIGITAL_GOODS", "TRAVEL"]).astype(int)
    high_amt = (amounts > 350).astype(int)

    # Log-odds risk score combining realistic fraud drivers
    logit = (
        -6.9
        + 2.3 * is_foreign_ip.astype(int)
        + 1.9 * device_is_new
        + 1.4 * high_amt
        + 1.1 * high_risk_cat
        + 0.9 * is_late_night
        + 1.0 * is_cnp.astype(int)
        + RNG.normal(0, 0.6, size=n_txns)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (RNG.random(n_txns) < fraud_prob).astype(int)

    # Boost fraudulent transaction amounts slightly & create short-burst velocity for fraud cards
    amounts = np.where((is_fraud == 1) & (amounts < 120), np.round(amounts * RNG.uniform(2.2, 4.5, size=n_txns), 2), amounts)

    # Build Gateway Authorizations DataFrame (sorted chronologically)
    gateway_df = pd.DataFrame({
        "auth_timestamp": auth_timestamps,
        "card_id": card_ids,
        "merchant_id": merchant_ids,
        "merchant_category": merchant_category,
        "entry_mode": entry_mode,
        "amount_usd": amounts,
        "currency": "USD",
        "card_country": card_country,
        "ip_country": ip_country,
        "device_is_new": device_is_new,
        "is_fraud": is_fraud,
    }).sort_values("auth_timestamp").reset_index(drop=True)

    gateway_df.insert(0, "txn_id", [f"PAY_{i:07d}" for i in range(1, n_txns + 1)])

    # ------------------------------------------------------------------
    # LEDGER 2: Bank Settlement File (with realistic reconciliation breaks)
    # ------------------------------------------------------------------
    bank_df = gateway_df[["txn_id", "auth_timestamp", "amount_usd", "currency"]].copy()
    bank_df.rename(columns={"amount_usd": "settled_amount_usd"}, inplace=True)

    # Standard settlement delay: 1 to 2 days (within T+2 SLA)
    settle_days = RNG.choice([1, 2], size=n_txns, p=[0.78, 0.22])

    # Break A: ~1.4% Delayed Settlements (T+4 to T+7 SLA breach)
    delayed_mask = RNG.random(n_txns) < 0.014
    settle_days = np.where(delayed_mask, RNG.integers(4, 8, size=n_txns), settle_days)

    bank_df["settlement_timestamp"] = bank_df["auth_timestamp"] + pd.to_timedelta(settle_days, unit="D")
    bank_df["bank_ref_id"] = [f"BNK_{i:07d}" for i in range(1, n_txns + 1)]

    # Break B: ~0.4% Short-Paid / FX Amount Variance ($5 to $45 missing)
    amt_break_mask = (RNG.random(n_txns) < 0.004) & (bank_df["settled_amount_usd"] > 30)
    shortfall = np.round(RNG.uniform(5.0, 45.0, size=n_txns), 2)
    bank_df["settled_amount_usd"] = np.where(
        amt_break_mask,
        np.round(np.maximum(1.0, bank_df["settled_amount_usd"] - shortfall), 2),
        bank_df["settled_amount_usd"],
    )

    # Break C: ~0.5% Missing Settlements (gateway dropout — never arrived at bank!)
    missing_bank_mask = RNG.random(n_txns) < 0.005
    bank_df = bank_df.loc[~missing_bank_mask, [
        "bank_ref_id", "txn_id", "settlement_timestamp", "settled_amount_usd", "currency"
    ]].reset_index(drop=True)

    # ------------------------------------------------------------------
    # LEDGER 3: Processor Interchange Fee File (with hidden overcharges)
    # ------------------------------------------------------------------
    # Contracted fee rate: CNP_ONLINE = 2.4% + $0.30 | In-Person = 1.6% + $0.15
    is_online_gw = gateway_df["entry_mode"] == "CNP_ONLINE"
    expected_fee = np.where(
        is_online_gw,
        gateway_df["amount_usd"] * 0.024 + 0.30,
        gateway_df["amount_usd"] * 0.016 + 0.15,
    )
    expected_fee = np.round(expected_fee, 2)

    # Break D: ~0.8% Interchange Fee Overcharges (+1.5% to +3.0% extra billed!)
    overcharge_mask = RNG.random(n_txns) < 0.008
    extra_rate = RNG.uniform(0.015, 0.030, size=n_txns)
    billed_fee = np.where(
        overcharge_mask,
        np.round(expected_fee + gateway_df["amount_usd"] * extra_rate, 2),
        expected_fee,
    )

    fees_df = pd.DataFrame({
        "fee_id": [f"FEE_{i:07d}" for i in range(1, n_txns + 1)],
        "txn_id": gateway_df["txn_id"],
        "entry_mode": gateway_df["entry_mode"],
        "billed_fee_usd": billed_fee,
        "fee_schedule_code": np.where(is_online_gw, "CNP_STD_240", "CP_STD_160"),
    })
    # Drop fee rows for missing settlements (unsettled txns have no clearing fee)
    fees_df = fees_df[fees_df["txn_id"].isin(bank_df["txn_id"])].reset_index(drop=True)

    # Save all 3 ledgers
    os.makedirs("data/raw", exist_ok=True)
    gateway_df.to_csv("data/raw/gateway_authorizations.csv", index=False)
    bank_df.to_csv("data/raw/bank_settlements.csv", index=False)
    fees_df.to_csv("data/raw/processor_fees.csv", index=False)

    print("\n" + "=" * 70)
    print("STAGE 1.2 COMPLETE — 3-WAY PAYMENT LEDGERS GENERATED")
    print("=" * 70)
    print(f"1. Gateway Authorizations: {len(gateway_df):,} rows  (Total Vol: ${gateway_df['amount_usd'].sum():,.2f})")
    print(f"2. Bank Settlements:       {len(bank_df):,} rows  (Missing payouts: {len(gateway_df) - len(bank_df):,})")
    print(f"3. Processor Fee Logs:     {len(fees_df):,} rows")
    print(f"Fraud Rate (Imbalanced):   {gateway_df['is_fraud'].mean() * 100:.2f}% ({gateway_df['is_fraud'].sum():,} fraud txns)")
    print("=" * 70)


if __name__ == "__main__":
    generate_ledgers(n_txns=80_000)
