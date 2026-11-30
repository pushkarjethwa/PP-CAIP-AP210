"""Trainer tool (run once): cut small, CLEAN teaching tables from the course data.

Learners never run this - the demos start from the cleaned CSVs in ../data.
Run from the courseware root:
    python Day3/Demos/Day3_Train_to_Docker_Series/tools/prepare_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parents[1]
COURSE = DEMO.parents[2]
OUT = DEMO / "data"
SEED = 42


def save(frame, name):
    frame = frame.copy()
    for col in frame.select_dtypes("float").columns:          # 8212200.0 -> 8212200
        values = frame[col].round(4)
        frame[col] = values.astype("int64") if (values % 1 == 0).all() else values
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(f"{name:20s} {len(frame):>7,} rows  {frame.shape[1]:>2} columns  missing values: {int(frame.isna().sum().sum())}")


# 1) Dubai apartment valuations 2024-2025 (regression: D01-D03)
p = pd.read_csv(COURSE / "data/property_valuations.csv")
p = p[(p.emirate == "Dubai") & (p.property_type == "Apartment") & (p.valuation_date >= "2024-01-01")]
p = p.dropna(subset=["building_age_years", "distance_to_metro_km"])
price_per_sqft = p.valuation_aed / p.size_sqft
p = p[price_per_sqft.between(price_per_sqft.quantile(0.005), price_per_sqft.quantile(0.995))]  # typing errors
p = p[p.community.map(p.community.value_counts()) >= 300]                                    # rare communities
apartments = p[["community", "view", "size_sqft", "bedrooms", "building_age_years", "floor",
                "furnished", "distance_to_metro_km", "valuation_aed"]].sample(6000, random_state=SEED)
save(apartments, "dubai_apartments")

# 2) Daily ATM-network cash withdrawals (regression / forecasting: D04)
atm = pd.read_parquet(COURSE / "checkpoints/atm_network_daily.parquet")
atm = (atm.reset_index() if "date" not in atm.columns else atm).sort_values("date")
atm = atm[["date", "withdrawal_aed", "is_weekend", "is_payday_window", "is_ramadan"]].copy()
atm["date"] = pd.to_datetime(atm["date"]).dt.strftime("%Y-%m-%d")
atm["cash_yesterday"] = atm.withdrawal_aed.shift(1)
atm["cash_same_day_last_week"] = atm.withdrawal_aed.shift(7)
atm["cash_avg_last_7_days"] = atm.withdrawal_aed.shift(1).rolling(7).mean()
save(atm.dropna().round(0), "atm_cash")

# 3) Credit applications (binary: D07 default; multiclass: D11 risk grade)
loans = pd.read_parquet(COURSE / "checkpoints/loan_features.parquet").sample(12000, random_state=SEED)
loans["has_aecb_score"] = loans.aecb_score.notna().astype(int)
loans["aecb_score"] = loans.aecb_score.fillna(0)          # 0 = no credit-bureau file (see has_aecb_score)
save(loans[["product", "employment_type", "employer_category", "salary_transfer", "months_at_employer",
            "monthly_salary_aed", "loan_amount_aed", "debt_burden_ratio", "has_aecb_score", "aecb_score",
            "num_prior_delinquencies_24m", "num_bureau_inquiries_6m", "risk_grade", "default_12m"]],
     "credit_applications")

# 4) Retail customers (binary: D08 churn). Gender and nationality left out on purpose (fairness).
cust = pd.read_parquet(COURSE / "checkpoints/customers_clean.parquet").sample(10000, random_state=SEED)
save(cust[["tenure_months", "num_products", "salary_transfer", "avg_balance_aed", "digital_logins_30d",
           "branch_visits_90d", "complaints_12m", "days_since_last_txn", "churned_6m"]], "customer_churn")

# 5) Card transactions (imbalanced binary: D09-D10 fraud) with a time-ordered train / valid / test split
cols = ["split", "amount_aed", "amount_vs_card_mean", "merchant_risk_score", "is_international",
        "is_new_country_for_card", "is_new_mcc_for_card", "is_night", "txn_count_1h", "txn_count_24h",
        "secs_since_prev", "card_tenure_months", "is_fraud"]
cards = pd.read_parquet(COURSE / "checkpoints/card_features.parquet", columns=cols).dropna()
sizes = {"train": 60000, "valid": 30000, "test": 30000}
fraud = pd.concat([cards[cards.split == s].sample(n, random_state=SEED) for s, n in sizes.items()])
save(fraud, "card_fraud")

# 6) Credit-card offer campaign (first classifier + confusion matrix: D05-D06).
#    Generated here (not cut from the course data) so the yes / no signal is clear for a first classifier.
rng = np.random.default_rng(7)
n = 5000
age = rng.integers(21, 66, n)
salary = np.round(np.exp(rng.normal(np.log(14000), 0.55, n)), -2).clip(4000, 120000)
salary_transfer = (rng.random(n) < 0.6).astype(int)
card_spend = np.round(salary * rng.uniform(0.0, 0.35, n) * (rng.random(n) < 0.8), -1)
logins = rng.poisson(np.where(age < 40, 12, 6))
score = (-2.0 + 1.4 * np.log(salary / 14000) + 0.00045 * card_spend + 1.2 * salary_transfer
         + 0.08 * (logins - 8) - 0.015 * (age - 40))
accepted = (rng.random(n) < 1 / (1 + np.exp(-3.5 * score))).astype(int)
save(pd.DataFrame({"age": age, "monthly_salary_aed": salary, "card_spend_aed": card_spend,
                   "digital_logins_30d": logins, "salary_transfer": salary_transfer,
                   "accepted_offer": accepted}), "card_offer_campaign")
