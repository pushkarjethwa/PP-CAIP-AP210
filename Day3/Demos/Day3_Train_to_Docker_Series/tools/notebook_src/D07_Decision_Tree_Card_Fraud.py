# %% [markdown]
# # D07 · Decision Tree — catch card fraud (when only 0.4% is fraud)
#
# **Business question:** flag fraudulent card transactions so the fraud team can block them.
#
# | | |
# |---|---|
# | **Task** | Binary classification with **heavy class imbalance** (1 = fraud) |
# | **Algorithm** | Decision Tree Classifier |
# | **Metrics** | **Precision–recall curve** & average precision (AP) · balanced accuracy · ROC-AUC · cost |
# | **New today** | Train / **validation** / test · tree chart · `class_weight` · choose the threshold by **cost** |

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import GridSearchCV, StratifiedKFold, FixedThresholdClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, PrecisionRecallDisplay, ConfusionMatrixDisplay)

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data
# The `split` column is already set **by time**: train = oldest transactions, then validation, then test (newest).

# %%
df = pd.read_csv("data/card_fraud.csv")
features = [c for c in df.columns if c not in ("split", "is_fraud")]
print(df.shape)
df.groupby("split")["is_fraud"].agg(transactions="size", frauds="sum", fraud_rate="mean")

# %% [markdown]
# ## 2 · Look at the data
# The number of transactions on the card in the last hour is a strong signal:

# %%
rate = df.groupby(df["txn_count_1h"].clip(upper=4))["is_fraud"].mean()
rate.index = ["1", "2", "3", "4+"]
rate.plot.bar(figsize=(6, 3.5), rot=0, title="Fraud rate by transactions on the card in the last hour")
plt.show()

# %% [markdown]
# ## 3 · Three sets: train · validation · test
# * **train** → the model learns
# * **validation** → *we* make choices (hyperparameters, threshold)
# * **test** → final, honest score — used once, at the end

# %%
train, valid, test = (df[df["split"] == s] for s in ("train", "valid", "test"))
X_train, y_train = train[features], train["is_fraud"]
X_valid, y_valid = valid[features], valid["is_fraud"]
X_test, y_test = test[features], test["is_fraud"]

# %% [markdown]
# ## 4 · The accuracy trap — extreme version
# "No transaction is ever fraud" scores **99.6% accuracy** and catches **zero** fraud.

# %%
never_fraud = np.zeros(len(y_valid))
print(f"Accuracy : {accuracy_score(y_valid, never_fraud):.2%}")
print(f"Recall   : {recall_score(y_valid, never_fraud):.0%}  <- frauds caught")
print(f"Balanced accuracy: {balanced_accuracy_score(y_valid, never_fraud):.0%}  <- average of recall on each class: no better than a coin")

# %% [markdown]
# For rare events we use **average precision (AP)** = area under the precision–recall curve.
# Baseline AP = the fraud rate (≈ 0.005); perfect = 1.0.
#
# ## 5 · A tree with no limits → overfitting

# %%
deep_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)

def ap(model, X, y):
    return average_precision_score(y, model.predict_proba(X)[:, 1])

print(f"Unlimited tree: depth {deep_tree.get_depth()}, {deep_tree.get_n_leaves()} leaves")
print(f"AP on train     : {ap(deep_tree, X_train, y_train):.3f}   <- memorised")
print(f"AP on validation: {ap(deep_tree, X_valid, y_valid):.3f}")

# %% [markdown]
# ## 6 · Chart: what does a small tree look like?
# A tree is a flowchart. Each box shows the question, how many transactions reached it, and the class mix.
# Orange = mostly genuine, blue = mostly fraud.

# %%
small_tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
plt.figure(figsize=(16, 6))
plot_tree(small_tree, feature_names=features, class_names=["genuine", "fraud"], filled=True,
          impurity=False, proportion=True, fontsize=9)
plt.show()

# %% [markdown]
# ## 7 · Tune the tree's hyperparameters
# | Hyperparameter | What it controls |
# |---|---|
# | `max_depth` | how many questions in a row |
# | `min_samples_leaf` | minimum transactions in a final box — stops the tree from chasing single cases |
# | `class_weight` | `"balanced"` makes each fraud count ~230× more → the tree pays attention to the rare class |
#
# **StratifiedKFold** keeps the same tiny fraud rate in every fold. Scoring = average precision.

# %%
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid={"max_depth": [3, 5, 7, 10],
                "min_samples_leaf": [1, 20, 50, 100],
                "class_weight": [None, "balanced"]},
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring="average_precision",
)
search.fit(X_train, y_train)
tree = search.best_estimator_
print("Best settings:", search.best_params_)
print(f"AP on train {ap(tree, X_train, y_train):.3f} | AP on validation {ap(tree, X_valid, y_valid):.3f}")

# %%
results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
results["param_class_weight"] = results["param_class_weight"].fillna("None")
results[["param_max_depth", "param_min_samples_leaf", "param_class_weight", "mean_test_score"]].head(8)

# %% [markdown]
# ## 8 · Chart: the precision–recall curve (validation set)
# Every point is one threshold: catching more fraud (recall →) costs more false alarms (precision ↓).

# %%
fig, ax = plt.subplots(figsize=(6, 4.5))
PrecisionRecallDisplay.from_estimator(tree, X_valid, y_valid, name="tuned tree", ax=ax)
PrecisionRecallDisplay.from_estimator(deep_tree, X_valid, y_valid, name="unlimited tree", ax=ax)
ax.axhline(y_valid.mean(), color="gray", linestyle="--", label="random guess")
ax.legend()
plt.show()

# %% [markdown]
# ## 9 · Choose the threshold by **cost** (on validation)
# Illustrative costs: a **missed fraud** costs AED 1,000 (refund + investigation).
# A **false alarm** costs AED 50 (a blocked genuine purchase, a call to the customer, an annoyed customer).

# %%
MISSED_FRAUD_COST, FALSE_ALARM_COST = 1000, 50

valid_prob = tree.predict_proba(X_valid)[:, 1]
thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
costs = []
for t in thresholds:
    flagged = valid_prob >= t
    missed = ((~flagged) & (y_valid == 1)).sum()
    false_alarms = (flagged & (y_valid == 0)).sum()
    costs.append(missed * MISSED_FRAUD_COST + false_alarms * FALSE_ALARM_COST)

best_threshold = thresholds[int(np.argmin(costs))]

plt.figure(figsize=(7, 3.5))
plt.plot(thresholds, np.array(costs) / 1000)
plt.axvline(best_threshold, color="red", linestyle="--", label=f"cheapest threshold = {best_threshold}")
plt.xlabel("threshold")
plt.ylabel("total cost (AED thousand)")
plt.title("Cost of fraud decisions on the validation set")
plt.legend()
plt.show()

# %% [markdown]
# **Bake the threshold into the model** with `FixedThresholdClassifier`, so the deployed API uses it too.

# %%
fraud_model = FixedThresholdClassifier(tree, threshold=best_threshold).fit(X_train, y_train)

# %% [markdown]
# ## 10 · Final evaluation on the **test** set (used only now)

# %%
def classification_metrics(model):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {"accuracy": accuracy_score(y_test, pred), "balanced accuracy": balanced_accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, prob),
            "average precision": average_precision_score(y_test, prob)}

pd.DataFrame({"tuned tree, threshold 0.5": classification_metrics(tree),
              f"tuned tree, threshold {best_threshold}": classification_metrics(fraud_model)})

# %%
ConfusionMatrixDisplay.from_estimator(fraud_model, X_test, y_test, display_labels=["genuine", "fraud"], cmap="Blues")
plt.title(f"Test set, threshold {best_threshold}")
plt.show()

# %% [markdown]
# Notice: **ROC-AUC looks excellent** even when precision is modest — with rare events, ROC can look
# flattering. Precision, recall and AP tell the real story.
#
# ## 11 · Save and deploy in Docker (port 8007)

# %%
joblib.dump(fraud_model, "models/d07_fraud_tree.joblib")

docker("build --quiet -t day3-d07 --build-arg MODEL_FILE=models/d07_fraud_tree.joblib .")
docker("rm --force day3-d07")
docker("run --detach --name day3-d07 -p 127.0.0.1:8007:8000 day3-d07")
wait_until_ready("http://localhost:8007")

# %% [markdown]
# ## 12 · Score two transactions

# %%
normal = {"amount_aed": 85, "amount_vs_card_mean": 0.9, "merchant_risk_score": 0.05, "is_international": 0,
          "is_new_country_for_card": 0, "is_new_mcc_for_card": 0, "is_night": 0, "txn_count_1h": 1,
          "txn_count_24h": 2, "secs_since_prev": 40000, "card_tenure_months": 60}
suspicious = {"amount_aed": 4200, "amount_vs_card_mean": 9.5, "merchant_risk_score": 0.8, "is_international": 1,
              "is_new_country_for_card": 1, "is_new_mcc_for_card": 1, "is_night": 1, "txn_count_1h": 4,
              "txn_count_24h": 6, "secs_since_prev": 90, "card_tenure_months": 3}

for name, txn in {"normal": normal, "suspicious": suspicious}.items():
    answer = requests.post("http://localhost:8007/predict", json=txn).json()
    action = "BLOCK" if answer["prediction"] == 1 else "allow"
    print(f"{name:10s} -> fraud probability {answer['probabilities']['1']:.0%} -> {action}")

# %% [markdown]
# ## Recap
# * With rare events, **accuracy is meaningless**: use precision, recall, **AP**, balanced accuracy.
# * Trees overfit easily → limit `max_depth` / `min_samples_leaf`. `class_weight="balanced"` helps the rare class.
# * Use a **validation** set for choices (hyperparameters, **threshold**), the **test** set once at the end.
# * The best threshold comes from **business costs**, not from 0.5.
#
# **Next — D08:** one tree is good — can a **forest** of trees do better?
