"""Measures the real numbers the Day 5 figures show, from the course data, and writes figure_data.json.

Run from the course root or anywhere inside it:  python make_data.py
The drift figure uses the same fraud model as Demo 11; the fairness figure uses the Day 3 churn scores, as Demo 14.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "data" / "generate_data.py").exists())
before = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
after = pd.read_csv(ROOT / "data" / "card_transactions_prod_2025Q4.csv.gz")
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months", "customer_age"]

# ---- Drift: channel and amount shares, Apr-Sep (training) vs September vs each live week ----
after["week"] = (pd.to_datetime(after["txn_ts"]) - pd.Timestamp("2025-10-01")).dt.days // 7
weeks = [after[after["week"] == w] for w in range(8)]                  # 8 full weeks, 1 Oct to 25 Nov
september = before[before["txn_ts"] >= "2025-09-01"]
CHANNELS = ["Contactless", "POS_Chip", "E-Commerce", "ATM", "Digital_Wallet"]
edges = np.quantile(before["amount_aed"], np.linspace(0, 1, 11))
edges[0], edges[-1] = -np.inf, np.inf
def channel_shares(rows):
    return [round(float((rows["channel"] == c).mean()), 4) for c in CHANNELS]
def amount_shares(rows):
    return [round(float(v), 4) for v in np.histogram(rows["amount_aed"], edges)[0] / len(rows)]

train, held_back = before.iloc[:1_000_000].sample(300_000, random_state=0), before.iloc[1_000_000:]
model = HistGradientBoostingClassifier(random_state=0).fit(train[FEATURES], train["is_fraud"])
cutoff = np.quantile(model.predict_proba(held_back[FEATURES])[:, 1], 0.99)
def catch_rate(rows):
    fraud = rows[rows["is_fraud"] == 1]
    return round(float((model.predict_proba(fraud[FEATURES])[:, 1] >= cutoff).mean()), 3)

drift = {
    "channels": CHANNELS,
    "amount_edges": [round(float(e), 2) for e in edges[1:-1]],
    "channel": {"train": channel_shares(before), "sep": channel_shares(september), "weeks": [channel_shares(w) for w in weeks]},
    "amount": {"train": amount_shares(before), "sep": amount_shares(september), "weeks": [amount_shares(w) for w in weeks]},
    "catch_before": catch_rate(held_back),
    "catch_weeks": [catch_rate(w) for w in weeks],
    "frauds_weeks": [int(w["is_fraud"].sum()) for w in weeks],
}

# ---- Fairness: churn campaign selection by nationality group, for several campaign sizes ----
customers = pd.read_parquet(ROOT / "checkpoints" / "customers_clean.parquet")
scores = pd.read_parquet(ROOT / "checkpoints" / "churn_scores.parquet")
test = customers.merge(scores, on="customer_id").query("split == 'test'")
groups = sorted(test["nationality_group"].unique())
fair = {"groups": groups, "sizes": [5, 10, 15, 20, 25, 30], "offer": [], "leavers_offered": [],
        "people": [int((test["nationality_group"] == g).sum()) for g in groups],
        "leave_rate": [round(float(test.loc[test["nationality_group"] == g, "churned_6m"].mean()), 3) for g in groups]}
for size in fair["sizes"]:
    offered = test["p_churn"] >= test["p_churn"].quantile(1 - size / 100)
    fair["offer"].append([round(float(offered[test["nationality_group"] == g].mean()), 4) for g in groups])
    leavers = test["churned_6m"] == 1
    fair["leavers_offered"].append([round(float(offered[leavers & (test["nationality_group"] == g)].mean()), 4) for g in groups])

out = {"drift": drift, "fair": fair}
(HERE / "figure_data.json").write_text(json.dumps(out, indent=1))
print("catch before", drift["catch_before"], "weeks", drift["catch_weeks"])
print("offer at 10%", dict(zip(groups, fair["offer"][1])))
