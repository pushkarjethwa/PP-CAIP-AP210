# %% [markdown]
# # D08 · Random Forest — a better fraud model and a daily alert budget
#
# **Business question:** the fraud team can review only **1% of transactions** a day.
# Which transactions should they look at, and how much fraud will they catch?
#
# | | |
# |---|---|
# | **Task** | Imbalanced binary classification (same data as D07) |
# | **Algorithm** | **Random Forest** Classifier (an *ensemble* of trees) vs D07's single tree |
# | **Metrics** | Average precision · ROC-AUC · **precision / recall / lift at a budget** · cumulative gains |
# | **New today** | Ensembles · `GridSearchCV` results table · feature importance (two ways) · gains chart |

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, FixedThresholdClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data (same train / validation / test split as D07)

# %%
df = pd.read_csv("data/card_fraud.csv")
features = [c for c in df.columns if c not in ("split", "is_fraud")]

train, valid, test = (df[df["split"] == s] for s in ("train", "valid", "test"))
X_train, y_train = train[features], train["is_fraud"]
X_valid, y_valid = valid[features], valid["is_fraud"]
X_test, y_test = test[features], test["is_fraud"]

# %% [markdown]
# ## 2 · Load D07's tree to beat
# *(Run D07 first — it saved this file.)*

# %%
d07_tree = joblib.load("models/d07_fraud_tree.joblib")

def ap(model, X, y):
    return average_precision_score(y, model.predict_proba(X)[:, 1])

print(f"D07 tree - average precision on validation: {ap(d07_tree, X_valid, y_valid):.3f}")

# %% [markdown]
# ## 3 · Random Forest: the wisdom of the crowd
# * Each tree sees a **random sample** of transactions and, at each question, a **random subset** of features.
# * So the trees make **different** mistakes. Averaging their votes cancels many of those mistakes.
#
# ### Tune the forest with `GridSearchCV`
# | Hyperparameter | Meaning |
# |---|---|
# | `n_estimators` | number of trees (more = more stable, slower; does not overfit) |
# | `max_depth` | depth of each tree |
# | `min_samples_leaf` | minimum transactions per final box |
# | `max_features` | share of features each question may choose from |
#
# 2 × 2 × 2 = 8 combinations × 3 folds = 24 forests (about a minute).

# %%
search = GridSearchCV(
    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    param_grid={"max_depth": [8, None],
                "min_samples_leaf": [1, 5],
                "max_features": ["sqrt", 0.5]},
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring="average_precision",
)
search.fit(X_train, y_train)
forest = search.best_estimator_
print("Best settings:", search.best_params_)

# %% [markdown]
# **Reading the search results:** one row per combination, ranked by the cross-validated score.

# %%
pd.DataFrame(search.cv_results_).sort_values("rank_test_score")[
    ["param_max_depth", "param_min_samples_leaf", "param_max_features", "mean_test_score", "std_test_score"]]

# %% [markdown]
# ## 4 · Forest vs single tree (validation set)

# %%
pd.DataFrame({
    name: {"average precision": ap(m, X_valid, y_valid),
           "ROC-AUC": roc_auc_score(y_valid, m.predict_proba(X_valid)[:, 1])}
    for name, m in {"D07 single tree": d07_tree, "Random Forest": forest}.items()
})

# %% [markdown]
# ## 5 · Feature importance — two ways
# * **Built-in importance:** how much each feature helped the trees split (quick, computed during training).
# * **Permutation importance:** shuffle one column on the *validation* set and measure how much the score drops.
#   A big drop = the model really depends on it. (Slower, but more trustworthy.)

# %%
builtin = pd.Series(forest.feature_importances_, index=features)
permuted = permutation_importance(forest, X_valid, y_valid, scoring="average_precision",
                                  n_repeats=3, random_state=42, n_jobs=-1)
permuted = pd.Series(permuted.importances_mean, index=features)

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
builtin.sort_values().plot.barh(ax=left, title="Built-in (impurity) importance")
permuted.sort_values().plot.barh(ax=right, title="Permutation importance (drop in AP)", color="tab:orange")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6 · From scores to a work queue: the 1% alert budget
# Sort transactions from **most to least suspicious**, then review the top 1%.
# * **precision@1%** — of the reviewed transactions, how many are fraud?
# * **recall@1%** — of all fraud, how much did we catch?
# * **lift** — how many times better than reviewing random transactions?

# %%
BUDGET = 0.01

def budget_report(model, X, y):
    prob = model.predict_proba(X)[:, 1]
    n_review = int(len(y) * BUDGET)
    reviewed = y.values[np.argsort(-prob)[:n_review]]       # truth for the top 1% most suspicious
    precision = reviewed.mean()
    return {"reviewed": n_review, "frauds caught": int(reviewed.sum()),
            "precision@1%": precision, "recall@1%": reviewed.sum() / y.sum(), "lift": precision / y.mean()}

pd.DataFrame({name: budget_report(m, X_test, y_test)
              for name, m in {"D07 single tree": d07_tree, "Random Forest": forest}.items()})

# %% [markdown]
# ### Chart: cumulative gains
# x = share of transactions reviewed (most suspicious first) · y = share of all fraud caught. We zoom in on the first 5%.
# The dashed diagonal is random reviewing.

# %%
def gains_curve(model, X, y):
    order = np.argsort(-model.predict_proba(X)[:, 1])
    caught = np.cumsum(y.values[order]) / y.sum()
    reviewed = np.arange(1, len(y) + 1) / len(y)
    return reviewed, caught

plt.figure(figsize=(6, 4.5))
for name, m in {"Random Forest": forest, "D07 single tree": d07_tree}.items():
    plt.plot(*gains_curve(m, X_test, y_test), label=name)
plt.plot([0, 0.05], [0, 0.05], "k--", label="random review")
plt.axvline(BUDGET, color="red", linestyle=":", label="1% budget")
plt.xlim(0, 0.05)                                   # zoom in on the first 5% reviewed
plt.xlabel("share of transactions reviewed")
plt.ylabel("share of fraud caught")
plt.title("Cumulative gains on the test set")
plt.legend()
plt.show()

# %% [markdown]
# ## 7 · Turn the budget into a threshold, then save
# The 1% budget = the probability of the transaction at the 99th percentile **on validation**.
# Everything above it becomes an alert. We bake it into the model again.

# %%
budget_threshold = float(np.quantile(forest.predict_proba(X_valid)[:, 1], 1 - BUDGET))
print(f"Alert when fraud probability >= {budget_threshold:.3f}")

alert_model = FixedThresholdClassifier(forest, threshold=budget_threshold).fit(X_train, y_train)
print(f"Share of TEST transactions flagged: {alert_model.predict(X_test).mean():.2%}")

joblib.dump(alert_model, "models/d08_fraud_forest.joblib")

# %% [markdown]
# ## 8 · Deploy in Docker (port 8008)

# %%
docker("build --quiet -t day3-d08 --build-arg MODEL_FILE=models/d08_fraud_forest.joblib .")
docker("rm --force day3-d08")
docker("run --detach --name day3-d08 -p 127.0.0.1:8008:8000 day3-d08")
wait_until_ready("http://localhost:8008")

# %% [markdown]
# ## 9 · Score transactions — same JSON as D07, better model

# %%
suspicious = {"amount_aed": 4200, "amount_vs_card_mean": 9.5, "merchant_risk_score": 0.8, "is_international": 1,
              "is_new_country_for_card": 1, "is_new_mcc_for_card": 1, "is_night": 1, "txn_count_1h": 4,
              "txn_count_24h": 6, "secs_since_prev": 90, "card_tenure_months": 3}

requests.post("http://localhost:8008/predict", json=suspicious).json()

# %% [markdown]
# **Same request to both APIs** — D07 (port 8007) and D08 (port 8008) can run side by side:

# %%
for port in (8007, 8008):
    print(port, requests.post(f"http://localhost:{port}/predict", json=suspicious).json())

# %% [markdown]
# ## Recap
# * A **Random Forest** = many different trees voting → usually beats a single tree.
# * `GridSearchCV.cv_results_` shows every combination you tried — read it, don't just take the winner.
# * **Permutation importance** shows what the model truly relies on.
# * Business framing: **precision / recall / lift at a budget** and the **gains chart**.
#
# **Next — D09:** more than two classes — predict a customer's **risk grade A–E**.
