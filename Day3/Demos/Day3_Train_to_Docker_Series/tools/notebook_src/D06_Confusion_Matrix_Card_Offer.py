# %% [markdown]
# # D06 · The confusion matrix — which mistakes does the model make?
#
# **Business question:** D05's model is right most of the time. But **which** customers does it get wrong,
# and which mistake hurts the bank more?
#
# | | |
# |---|---|
# | **Task** | Binary classification (same data and model as D05) |
# | **Algorithm** | D05's Decision Tree + a decision **threshold** |
# | **Metrics** | **Confusion matrix** (TN · FP · FN · TP) → accuracy · precision · recall · specificity · F1, **by hand** |
# | **New today** | reading the 4 boxes · normalised views · how the threshold moves the matrix · the matrix of the **live API** |

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split, FixedThresholdClassifier
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, precision_score, recall_score, f1_score)

from helpers import docker, wait_until_ready

# %% [markdown]
# ## 1 · Same data, same split, same model as D05
# Same `random_state` → exactly the same test customers. *(Run D05 first — it saved the model.)*

# %%
df = pd.read_csv("data/card_offer_campaign.csv")
features = ["age", "monthly_salary_aed", "card_spend_aed", "digital_logins_30d", "salary_transfer"]
X, y = df[features], df["accepted_offer"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

model = joblib.load("models/d05_card_offer_tree.joblib")
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.1%} - but which customers are wrong?")

# %% [markdown]
# ## 2 · Count right and wrong answers in a 2 × 2 table
# Rows = what really happened · columns = what the model said.

# %%
pd.crosstab(y_test, y_pred, rownames=["actual"], colnames=["predicted"])

# %% [markdown]
# ### The four boxes ("positive" = the model says **yes**)
# | | predicted **0** (do not call) | predicted **1** (call) |
# |---|---|---|
# | **actual 0** (would say no) | **TN** true negative ✔ — correctly not called | **FP** false positive ✘ — wasted call |
# | **actual 1** (would say yes) | **FN** false negative ✘ — **missed sale** | **TP** true positive ✔ — called, said yes |
#
# How to read the name: the second word is what the model **said** (positive / negative),
# the first word says whether it was **right** (true / false).

# %%
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TN = {tn:4d}   FP = {fp:4d}")
print(f"FN = {fn:4d}   TP = {tp:4d}")
print(f"Total = {tn + fp + fn + tp} test customers")

# %% [markdown]
# ## 3 · Chart: the confusion matrix

# %%
labels = ["no (0)", "yes (1)"]
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=labels, cmap="Blues")
plt.title("Confusion matrix - test set, threshold 0.5")
plt.show()

# %% [markdown]
# A good model has **big numbers on the diagonal** (top-left TN, bottom-right TP) and small numbers elsewhere.
#
# ## 4 · Every metric is built from these four numbers
# We compute each one **by hand** and check it against scikit-learn.

# %%
precision = tp / (tp + fp)
recall = tp / (tp + fn)

pd.DataFrame({
    "formula": ["(TP + TN) / all", "TP / (TP + FP)", "TP / (TP + FN)", "TN / (TN + FP)", "2·P·R / (P + R)"],
    "question it answers": ["how often is the model right?",
                            "of the customers we call, how many say yes?",
                            "of all yes-customers, how many do we call?",
                            "of all no-customers, how many do we leave alone?",
                            "one number that balances precision and recall"],
    "by hand": [(tp + tn) / (tp + tn + fp + fn), precision, recall, tn / (tn + fp),
                2 * precision * recall / (precision + recall)],
    "scikit-learn": [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred),
                     recall_score(y_test, y_pred), recall_score(y_test, y_pred, pos_label=0),
                     f1_score(y_test, y_pred)],
}, index=["accuracy", "precision", "recall", "specificity", "F1"]).round(3)

# %% [markdown]
# Tip: **specificity** is simply the recall of class 0 → `recall_score(..., pos_label=0)`.
#
# ## 5 · Two normalised views
# * `normalize="true"` → each **row** adds up to 100% → the diagonal shows **specificity** and **recall**
# * `normalize="pred"` → each **column** adds up to 100% → bottom-right shows **precision**

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true", values_format=".0%",
                                        display_labels=labels, cmap="Greens", colorbar=False, ax=left)
left.set_title("normalize='true'  (rows = 100%)")
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="pred", values_format=".0%",
                                        display_labels=labels, cmap="Oranges", colorbar=False, ax=right)
right.set_title("normalize='pred'  (columns = 100%)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6 · The threshold moves the matrix
# `predict` says "yes" when the probability is **above 0.5**. That 0.5 is only a default — we can choose another threshold.
# Same model, same probabilities — only the **decision rule** changes.

# %%
probability_yes = model.predict_proba(X_test)[:, 1]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, threshold in zip(axes, [0.15, 0.5, 0.8]):
    decision = (probability_yes > threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(y_test, decision, display_labels=labels, cmap="Blues",
                                            colorbar=False, ax=ax)
    ax.set_title(f"threshold {threshold}")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Lower** threshold → we call more people: **FN ↓** (fewer missed sales) but **FP ↑** (more wasted calls).
# **Higher** threshold → the opposite. The same trade-off as a table:

# %%
rows = []
for threshold in [0.1, 0.15, 0.35, 0.5, 0.7, 0.8, 0.9]:
    decision = (probability_yes > threshold).astype(int)
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, decision).ravel()
    rows.append({"threshold": threshold, "calls made": t_tp + t_fp, "TP sales": t_tp, "FP wasted calls": t_fp,
                 "FN missed sales": t_fn, "precision": precision_score(y_test, decision),
                 "recall": recall_score(y_test, decision)})
pd.DataFrame(rows).set_index("threshold").round(3)

# %% [markdown]
# ## 7 · A business decision: call everyone with probability above 0.15
# Marketing says: *a missed sale hurts more than a wasted phone call.* So we lower the threshold to 0.15.
# `FixedThresholdClassifier` **bakes the threshold into the model**, so the API uses it too.

# %%
POLICY_THRESHOLD = 0.15
call_model = FixedThresholdClassifier(model, threshold=POLICY_THRESHOLD).fit(X_train, y_train)

rows = []
for name, pred in {"D05 model, threshold 0.5": y_pred,
                   f"D06 model, threshold {POLICY_THRESHOLD}": call_model.predict(X_test)}.items():
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, pred).ravel()
    rows.append({"model": name, "calls made": t_tp + t_fp, "FN missed sales": t_fn, "FP wasted calls": t_fp,
                 "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred)})
pd.DataFrame(rows).set_index("model").round(3)

# %% [markdown]
# ## 8 · Save and deploy in Docker (port 8006)

# %%
joblib.dump(call_model, "models/d06_card_offer_threshold.joblib")

docker("build --quiet -t day3-d06 --build-arg MODEL_FILE=models/d06_card_offer_threshold.joblib .")
docker("rm --force day3-d06")
docker("run --detach --name day3-d06 -p 127.0.0.1:8006:8000 day3-d06")
wait_until_ready("http://127.0.0.1:8006")

# %% [markdown]
# ## 9 · Same customer, two APIs, two decisions
# D05's API (port 8005) and D06's API (port 8006) see the **same probability** but use a different threshold.

# %%
borderline = {"age": 30, "monthly_salary_aed": 16000, "card_spend_aed": 3500,
              "digital_logins_30d": 10, "salary_transfer": 0}

for port, name in [(8005, "D05 API, threshold 0.5"), (8006, f"D06 API, threshold {POLICY_THRESHOLD}")]:
    answer = requests.post(f"http://127.0.0.1:{port}/predict", json=borderline).json()
    print(f"{name}: probability of yes = {answer['probabilities']['1']:.0%} -> prediction {answer['prediction']}")

# %% [markdown]
# ## 10 · The confusion matrix of the **live** API
# In real life we check the deployed model, not the notebook. Send 300 test customers to the container,
# collect its answers, and build the confusion matrix from them.

# %%
batch = X_test.head(300)
api_answers = [requests.post("http://127.0.0.1:8006/predict", json=customer).json()["prediction"]
               for customer in batch.to_dict(orient="records")]

ConfusionMatrixDisplay.from_predictions(y_test.head(300), api_answers, display_labels=labels, cmap="Purples")
plt.title("Live API on port 8006 - 300 test customers")
plt.show()

print("API answers identical to the notebook model:", list(api_answers) == list(call_model.predict(batch)))

# %% [markdown]
# ## Recap
# * The **confusion matrix** counts the 4 outcomes: TN, FP, FN, TP.
# * **Every** classification metric is a ratio of these 4 numbers: accuracy, precision, recall, specificity, F1.
# * `normalize="true"` → recall per class (rows); `normalize="pred"` → precision per class (columns).
# * The **threshold** moves customers between boxes: fewer FN ⇄ more FP. Choosing it is a **business** decision.
#
# **Next — D07:** a new algorithm, **Logistic Regression**, on loan defaults — plus ROC-AUC and log loss.
