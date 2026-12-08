"""Day 5 | Slide 3 | Pack the model, fingerprint it, and never open a stranger's pickle (complete solution)."""

# %% Setup

import hashlib
import json
import pickle
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz").sample(100_000, random_state=0)
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device", "card_tenure_months"]
OUT = Path("demo_output")
OUT.mkdir(exist_ok=True)

# %% 1. Pack the whole kit in one file

print("\nStep 1: Pack the whole kit in one file")
kit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
kit.fit(payments[FEATURES], payments["is_fraud"])
joblib.dump(kit, OUT / "fraud_model.joblib")
label = {"name": "mizan-fraud", "version": 1, "features": FEATURES, "trained_on_rows": len(payments)}
(OUT / "fraud_model.json").write_text(json.dumps(label, indent=2))
print("Steps inside the file:", [name for name, _ in kit.steps])
print("Label saved beside it:", label)

# %% 2. Fingerprint it, then change one bit

print("\nStep 2: Fingerprint it, then change one bit")
saved = (OUT / "fraud_model.joblib").read_bytes()
fingerprint = hashlib.sha256(saved).hexdigest()
print(f"Fingerprint of {len(saved):,} bytes: {fingerprint[:20]}...")
tampered = bytearray(saved)
tampered[len(saved) // 2] ^= 1                       # flip one bit in the middle of the file
print("Fingerprint after one bit changed:", hashlib.sha256(tampered).hexdigest()[:20] + "...")
print("Release gate:", "LOAD" if hashlib.sha256(tampered).hexdigest() == fingerprint else "REFUSE - the file is not the one we approved")

# %% 3. Opening a pickle can run code

print("\nStep 3: Opening a pickle can run code")
class Stranger:                                        # anyone can write a class like this
    def __reduce__(self):
        return (print, (">>> This line ran just because the file was OPENED. It could have been anything.",))

(OUT / "from_a_stranger.pkl").write_bytes(pickle.dumps(Stranger()))
pickle.loads((OUT / "from_a_stranger.pkl").read_bytes())
print("Rule: only load model files from your own registry, and check the fingerprint first.")
