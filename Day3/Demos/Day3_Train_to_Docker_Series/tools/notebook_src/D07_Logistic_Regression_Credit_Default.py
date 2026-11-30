# %% [markdown]
# # D07 · Logistic Regression — will this loan applicant default?
#
# **Business question:** before approving a loan, estimate the chance the applicant will **default** (stop paying)
# within 12 months.
#
# | | |
# |---|---|
# | **Task** | **Binary classification**: predict a class (1 = default, 0 = pays back) **and** a probability |
# | **Algorithm** | Logistic Regression |
# | **Metrics** | Confusion matrix · accuracy · precision · recall · specificity · F1 · ROC-AUC · log loss |
# | **New today** | Probabilities from a linear model · the accuracy trap · `C` · the full metric set (confusion matrix: see D06) · threshold table |

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data

# %%
df = pd.read_csv("data/credit_applications.csv")
df.head()

# %% [markdown]
# ## 2 · Look at the data
# How many applicants default? And does their history matter?

# %%
print(f"Default rate: {df['default_12m'].mean():.1%}")

df.groupby("num_prior_delinquencies_24m")["default_12m"].mean().plot.bar(
    figsize=(7, 3.5), rot=0, title="Default rate by number of late payments in the last 24 months")
plt.ylabel("default rate")
plt.show()

# %% [markdown]
# Only **7.5%** default → the classes are **imbalanced**. Keep that in mind.
#
# ## 3 · Features, target and a **stratified** split
# `stratify=y` keeps the same 7.5% default rate in both train and test.
# (We leave out `risk_grade` — that is what D11 predicts.)

# %%
categorical = ["product", "employment_type", "employer_category"]
numeric = ["salary_transfer", "months_at_employer", "monthly_salary_aed", "loan_amount_aed",
           "debt_burden_ratio", "has_aecb_score", "aecb_score",
           "num_prior_delinquencies_24m", "num_bureau_inquiries_6m"]

X = df[categorical + numeric]
y = df["default_12m"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(f"Default rate - train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")

# %% [markdown]
# ## 4 · Baseline — and the **accuracy trap**
# A "model" that says **nobody** ever defaults is right 92.5% of the time... and completely useless.

# %%
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)
print(f"Baseline accuracy: {accuracy_score(y_test, baseline_pred):.1%}")
print(f"Defaulters caught: {recall_score(y_test, baseline_pred):.0%}")

# %% [markdown]
# ## 5 · Train Logistic Regression
# Logistic Regression = a weighted sum of the features (like Linear Regression), squeezed by the **sigmoid**
# curve into a **probability between 0 and 1**. We one-hot the text columns and scale the numbers.

# %%
prepare = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), categorical),
    (StandardScaler(), numeric),
)
model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

# %% [markdown]
# ### Probabilities → classes
# `predict_proba` gives the probability. `predict` turns it into 0/1 using a **threshold of 0.5**.

# %%
sample = X_test.head(6)
pd.DataFrame({
    "probability of default": model.predict_proba(sample)[:, 1],
    "predicted class (0.5)": model.predict(sample),
    "what really happened": y_test.head(6).values,
})

# %% [markdown]
# ### Parameters: the learned weights
# Positive weight → **raises** the default risk; negative → **lowers** it. (Numbers were scaled, so sizes compare.)

# %%
weights = pd.Series(model[-1].coef_[0], index=model[0].get_feature_names_out()).sort_values()
weights.plot.barh(figsize=(7, 6), title="Logistic Regression weights (log-odds)")
plt.show()

# %% [markdown]
# **Hyperparameter:** `C` controls regularisation (small `C` = strong penalty, like a big `alpha` in D03).
# A quick 5-fold check shows the default `C=1` is fine:

# %%
for C in [0.01, 0.1, 1, 10]:
    auc = cross_val_score(make_pipeline(prepare, LogisticRegression(C=C, max_iter=1000)),
                          X_train, y_train, cv=5, scoring="roc_auc").mean()
    print(f"C = {C:>5}:  cross-validated ROC-AUC = {auc:.3f}")

# %% [markdown]
# ## 6 · Evaluate on the test set
# ### The confusion matrix — the base of every classification metric (recap of D06)
# |  | predicted: pays | predicted: default |
# |---|---|---|
# | **really pays** | TN (true negative) | FP (false alarm) |
# | **really defaults** | FN (missed defaulter) | TP (caught) |

# %%
y_pred = model.predict(X_test)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["pays", "default"], cmap="Blues")
plt.title("Confusion matrix (threshold 0.5)")
plt.show()

# %%
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
y_prob = model.predict_proba(X_test)[:, 1]

pd.Series({
    "Accuracy    (TP+TN) / all": accuracy_score(y_test, y_pred),
    "Precision   TP / (TP+FP)  - of the flagged, how many default?": precision_score(y_test, y_pred),
    "Recall      TP / (TP+FN)  - of the defaulters, how many caught?": recall_score(y_test, y_pred),
    "Specificity TN / (TN+FP)  - of the good payers, how many approved?": tn / (tn + fp),
    "F1          balance of precision and recall": f1_score(y_test, y_pred),
    "ROC-AUC     ranking quality (0.5 = random, 1 = perfect)": roc_auc_score(y_test, y_prob),
    "Log loss    quality of the probabilities (lower = better)": log_loss(y_test, y_prob),
}).to_frame("score")

# %% [markdown]
# Accuracy looks great, but **recall is low**: at 0.5 we miss most defaulters. ROC-AUC is good (~0.85), so the
# model *ranks* applicants well — the problem is the **threshold**.
#
# ## 7 · Move the threshold
# The threshold is a **business decision**. Lower threshold → catch more defaulters (recall ↑) but reject more
# good customers (precision ↓).

# %%
rows = []
for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:
    flagged = (y_prob >= threshold).astype(int)
    rows.append({"threshold": threshold,
                 "applicants flagged": flagged.sum(),
                 "precision": precision_score(y_test, flagged),
                 "recall": recall_score(y_test, flagged),
                 "F1": f1_score(y_test, flagged)})
pd.DataFrame(rows)

# %%
thresholds = [t / 100 for t in range(5, 80)]
plt.figure(figsize=(7, 4))
plt.plot(thresholds, [precision_score(y_test, y_prob >= t, zero_division=0) for t in thresholds], label="precision")
plt.plot(thresholds, [recall_score(y_test, y_prob >= t) for t in thresholds], label="recall")
plt.xlabel("threshold")
plt.title("The precision / recall trade-off")
plt.legend()
plt.show()

# %%
print(classification_report(y_test, (y_prob >= 0.2).astype(int), target_names=["pays", "default"]))

# %% [markdown]
# ## 8 · Save the model
# The model returns **probabilities**, so the bank can choose its own threshold later.

# %%
joblib.dump(model, "models/d07_credit_default_logreg.joblib")

# %% [markdown]
# ## 9 · Deploy in Docker (port 8007)

# %%
docker("build --quiet -t day3-d07 --build-arg MODEL_FILE=models/d07_credit_default_logreg.joblib .")
docker("rm --force day3-d07")
docker("run --detach --name day3-d07 -p 127.0.0.1:8007:8000 day3-d07")
wait_until_ready("http://127.0.0.1:8007")

# %% [markdown]
# ## 10 · Score a new applicant
# A classifier's API returns the class **and** the probability of each class.

# %%
applicant = {
    "product": "Personal_Loan",
    "employment_type": "Private",
    "employer_category": "C",
    "salary_transfer": 0,
    "months_at_employer": 8,
    "monthly_salary_aed": 9000,
    "loan_amount_aed": 120000,
    "debt_burden_ratio": 0.48,
    "has_aecb_score": 1,
    "aecb_score": 590,
    "num_prior_delinquencies_24m": 2,
    "num_bureau_inquiries_6m": 4,
}
result = requests.post("http://127.0.0.1:8007/predict", json=applicant).json()
result

# %%
p_default = result["probabilities"]["1"]
print(f"Probability of default: {p_default:.0%}")
print("Bank policy (threshold 0.2):", "REFER to credit officer" if p_default >= 0.2 else "APPROVE")

# %% [markdown]
# ## Recap
# * Classification predicts a **class** and a **probability**. Logistic Regression = weighted sum → sigmoid.
# * With imbalanced data, **accuracy lies**. Read the **confusion matrix**, precision, recall, F1.
# * **ROC-AUC** = ranking quality; **log loss** = probability quality.
# * The **threshold** is a business choice: it trades precision against recall.
#
# **Next — D08:** a very different classifier — **k-Nearest Neighbours** — and the ROC curve.
