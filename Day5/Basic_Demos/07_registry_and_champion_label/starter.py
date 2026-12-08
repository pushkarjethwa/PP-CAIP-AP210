"""Day 5 | Slide 7 | Registry and champion label (starter)."""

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

# Fill each TODO in order. Run the file after you add each step.

# An untouched starter only loads the setup and lists the steps.

# %% 1. Log two candidates as numbered versions

# TODO Train two candidates inside mlflow runs, log the PR-AUC and register both under mizan-fraud.
print("\nStep 1: Log two candidates as numbered versions")

# %% 2. Put the champion label on version 1

# TODO Set the champion alias to version 1 and load models:/mizan-fraud@champion.
print("\nStep 2: Put the champion label on version 1")

# %% 3. Promote version 2, then roll back

# TODO Move the alias to version 2, then back to 1, printing who is live each time.
print("\nStep 3: Promote version 2, then roll back")
