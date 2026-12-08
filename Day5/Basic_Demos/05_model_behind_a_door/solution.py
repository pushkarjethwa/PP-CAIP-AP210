"""Day 5 | Slide 5 | Put the model behind a door that checks every request (complete solution)."""

# %% Setup

import warnings

warnings.filterwarnings("ignore")                    # keep library notices out of the class demo

from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
history = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz").sample(200_000, random_state=0)
FEATURES = ["amount_aed", "distance_from_home_km", "customer_age"]
model = HistGradientBoostingClassifier(random_state=0).fit(history[FEATURES], history["is_fraud"])
model_calls = 0

# %% 1. Build the door: a contract for every request

print("\nStep 1: Build the door: a contract for every request")
class Payment(BaseModel):
    amount_aed: float = Field(gt=0, le=500_000)      # no free or negative payments
    distance_from_home_km: float = Field(ge=0)
    customer_age: int = Field(ge=18, le=100)          # card holders are adults

app = FastAPI(title="MIZAN fraud score")

@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v1"}

@app.post("/v1/score")
def score(payment: Payment):
    global model_calls
    model_calls += 1
    risk = model.predict_proba(pd.DataFrame([payment.model_dump()]))[0, 1]
    return {"fraud_risk_percent": round(100 * float(risk), 3), "model_version": "v1"}

client = TestClient(app)                              # lets us knock on the door without a server
print("Health check:", client.get("/health").json())

# %% 2. Knock with a good request

print("\nStep 2: Knock with a good request")
reply = client.post("/v1/score", json={"amount_aed": 120, "distance_from_home_km": 3, "customer_age": 41})
print(reply.status_code, reply.json())

# %% 3. Knock with bad requests

print("\nStep 3: Knock with bad requests")
for bad in [{"amount_aed": 120, "distance_from_home_km": 3, "customer_age": -5},
            {"amount_aed": "lots", "distance_from_home_km": 3, "customer_age": 40},
            {"amount_aed": 120, "customer_age": 40}]:
    reply = client.post("/v1/score", json=bad)
    problem = reply.json()["detail"][0]
    print(reply.status_code, "rejected:", problem["loc"][-1], "-", problem["msg"])
print("Requests sent: 4. Times the model actually ran:", model_calls)
