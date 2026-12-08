"""Day 5 | Slide 7 | A model registry: versions, a champion label and a one-line rollback (complete solution)."""

# %% Setup

import logging
import shutil
import warnings

warnings.filterwarnings("ignore")                    # keep library notices out of the class demo

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logging.getLogger("mlflow").setLevel(logging.ERROR)

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data" / "generate_data.py").exists())
payments = pd.read_csv(ROOT / "data" / "card_transactions.csv.gz")
train, check = payments.iloc[:1_000_000].sample(300_000, random_state=0), payments.iloc[1_000_000:]
FEATURES = ["amount_aed", "merchant_risk_score", "distance_from_home_km", "is_new_device",
            "is_3ds_authenticated", "card_tenure_months"]

OUT = Path("demo_output")
shutil.rmtree(OUT, ignore_errors=True)               # start the registry fresh each time
OUT.mkdir()
mlflow.set_tracking_uri(f"sqlite:///{OUT / 'registry.db'}")
mlflow.set_experiment(experiment_id=mlflow.create_experiment("mizan-fraud", artifact_location=(OUT / "files").resolve().as_uri()))
registry = MlflowClient()

def who_is_live():
    version = registry.get_model_version_by_alias("mizan-fraud", "champion")
    mlflow.sklearn.load_model("models:/mizan-fraud@champion")        # what the fraud app does at start-up
    return f"version {version.version} ({registry.get_run(version.run_id).info.run_name})"

# %% 1. Log two candidates as numbered versions

print("\nStep 1: Log two candidates as numbered versions")
candidates = {"simple-logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
              "boosted-trees": HistGradientBoostingClassifier(random_state=0)}
for name, model in candidates.items():
    with mlflow.start_run(run_name=name):
        model.fit(train[FEATURES], train["is_fraud"])
        pr_auc = average_precision_score(check["is_fraud"], model.predict_proba(check[FEATURES])[:, 1])
        mlflow.log_params({"model": name, "rows": len(train)})
        mlflow.log_metric("pr_auc", pr_auc)
        mlflow.sklearn.log_model(model, name="model", registered_model_name="mizan-fraud", serialization_format="cloudpickle")
    print(f"   {name}: PR-AUC {pr_auc:.3f}")

# %% 2. Put the champion label on version 1

print("\nStep 2: Put the champion label on version 1")
registry.set_registered_model_alias("mizan-fraud", "champion", 1)
print("The fraud app asks for 'models:/mizan-fraud@champion' and gets", who_is_live())

# %% 3. Promote version 2, then roll back

print("\nStep 3: Promote version 2, then roll back")
registry.set_registered_model_alias("mizan-fraud", "champion", 2)
print("After promotion:", who_is_live())
registry.set_registered_model_alias("mizan-fraud", "champion", 1)
print("After rollback: ", who_is_live())
print("No code changed and no file was copied. Only the label moved, and the registry recorded each move.")
