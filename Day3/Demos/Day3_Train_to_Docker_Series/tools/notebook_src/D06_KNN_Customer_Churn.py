# %% [markdown]
# # D06 · k-Nearest Neighbours — which customers are about to leave?
#
# **Business question:** the retention team wants a churn score for each customer, so they can call the
# riskiest ones first.
#
# | | |
# |---|---|
# | **Task** | Binary classification (1 = churns in the next 6 months) |
# | **Algorithm** | k-Nearest Neighbours (kNN), compared with Logistic Regression |
# | **Metrics** | **ROC curve** and **ROC-AUC**, accuracy |
# | **New today** | Why **scaling** matters · the hyperparameter `k` · ROC curve chart |

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, RocCurveDisplay

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data

# %%
df = pd.read_csv("data/customer_churn.csv")
df.head()

# %% [markdown]
# ## 2 · Look at the data — two quick charts

# %%
print(f"Churn rate: {df['churned_6m'].mean():.1%}")

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
df.groupby("salary_transfer")["churned_6m"].mean().plot.bar(ax=left, rot=0, title="Churn rate by salary transfer")
df.groupby("num_products")["churned_6m"].mean().plot.bar(ax=right, rot=0, title="Churn rate by number of products")
plt.show()

# %% [markdown]
# Customers who move their salary here, or hold more products, churn less.
#
# ## 3 · Features, target, stratified split

# %%
X = df.drop(columns="churned_6m")
y = df["churned_6m"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# %% [markdown]
# ## 4 · How kNN works
# To score a customer, kNN finds the **k most similar customers** in the training data (the "neighbours")
# and reports the share of them who churned. 25 neighbours, 5 churned → probability 0.20.
#
# "Similar" = small **distance** between feature values. That causes a problem:

# %%
X_train.describe().loc[["min", "max"]]

# %% [markdown]
# `avg_balance_aed` goes up to **millions**, `complaints_12m` only to 3. Without scaling, the distance is
# almost only about balance — every other feature is ignored. **StandardScaler** puts all features on the same scale.

# %%
unscaled = KNeighborsClassifier(n_neighbors=25).fit(X_train, y_train)
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)).fit(X_train, y_train)

print(f"ROC-AUC without scaling: {roc_auc_score(y_test, unscaled.predict_proba(X_test)[:, 1]):.3f}   (0.5 = coin flip)")
print(f"ROC-AUC with scaling   : {roc_auc_score(y_test, scaled.predict_proba(X_test)[:, 1]):.3f}")

# %% [markdown]
# ## 5 · Choose the hyperparameter `k` with cross-validation
# * `k = 1`: copies the single closest customer → memorises the training data (**overfitting**).
# * very large `k`: everybody gets the average → too simple (**underfitting**).
#
# Pipeline step names are lower-case class names, so the setting is `kneighborsclassifier__n_neighbors`.

# %%
k_values = [1, 3, 5, 11, 25, 51, 101, 201, 401]
search = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsClassifier()),
    param_grid={"kneighborsclassifier__n_neighbors": k_values},
    cv=5, scoring="roc_auc", return_train_score=True,
)
search.fit(X_train, y_train)
print("Best k:", search.best_params_["kneighborsclassifier__n_neighbors"])

# %%
results = pd.DataFrame(search.cv_results_)
plt.figure(figsize=(7, 4))
plt.plot(k_values, results["mean_train_score"], "o-", label="training folds")
plt.plot(k_values, results["mean_test_score"], "o-", label="validation folds")
plt.xscale("log")
plt.xlabel("k (number of neighbours)")
plt.ylabel("ROC-AUC")
plt.title("k = 1 memorises the training data; larger k generalises")
plt.legend()
plt.show()

# %% [markdown]
# ## 6 · Evaluate: the ROC curve
# The ROC curve tries **every** threshold and plots:
# * y-axis: **True Positive Rate** (recall) — churners we catch
# * x-axis: **False Positive Rate** — loyal customers we bother by mistake
#
# The closer the curve hugs the **top-left** corner, the better. **AUC** = area under the curve
# (0.5 = random guessing, 1.0 = perfect). We compare with a Logistic Regression (D05's algorithm).

# %%
knn = search.best_estimator_
logreg = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
RocCurveDisplay.from_estimator(knn, X_test, y_test, name="kNN (best k)", ax=ax)
RocCurveDisplay.from_estimator(logreg, X_test, y_test, name="Logistic Regression", ax=ax)
RocCurveDisplay.from_estimator(unscaled, X_test, y_test, name="kNN without scaling", ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="random guess")
ax.legend()
ax.set_title("ROC curves on the test set")
plt.show()

# %%
pd.DataFrame({
    name: {"ROC-AUC": roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]),
           "Accuracy": accuracy_score(y_test, m.predict(X_test))}
    for name, m in {"kNN (best k)": knn, "Logistic Regression": logreg}.items()
})

# %% [markdown]
# * kNN with a good `k` is close to Logistic Regression. Simple models are often hard to beat!
# * Accuracy barely moves (most customers stay) — **ROC-AUC** is the better yardstick for ranking customers.
# * Note: kNN has **no weights** to learn. Its "training" just stores the data → slower predictions on big data.
#
# ## 7 · Save the model (scaler + kNN in one pipeline)

# %%
joblib.dump(knn, "models/d06_churn_knn.joblib")

# %% [markdown]
# ## 8 · Deploy in Docker (port 8006)

# %%
docker("build --quiet -t day3-d06 --build-arg MODEL_FILE=models/d06_churn_knn.joblib .")
docker("rm --force day3-d06")
docker("run --detach --name day3-d06 -p 127.0.0.1:8006:8000 day3-d06")
wait_until_ready("http://localhost:8006")

# %% [markdown]
# ## 9 · Score two customers

# %%
loyal = {"tenure_months": 96, "num_products": 4, "salary_transfer": 1, "avg_balance_aed": 85000,
         "digital_logins_30d": 30, "branch_visits_90d": 1, "complaints_12m": 0, "days_since_last_txn": 1}
at_risk = {"tenure_months": 5, "num_products": 1, "salary_transfer": 0, "avg_balance_aed": 1200,
           "digital_logins_30d": 2, "branch_visits_90d": 0, "complaints_12m": 2, "days_since_last_txn": 40}

for name, customer in {"loyal": loyal, "at risk": at_risk}.items():
    answer = requests.post("http://localhost:8006/predict", json=customer).json()
    print(f"{name:8s} -> churn probability {answer['probabilities']['1']:.0%}")

# %% [markdown]
# ## Recap
# * **kNN** predicts from the k most similar examples — no weights are learned.
# * Distance-based models **need scaling**.
# * `k` is a **hyperparameter**: small k overfits, huge k underfits → choose with cross-validation.
# * The **ROC curve** shows all thresholds at once; **AUC** summarises it in one number.
#
# **Next — D07:** a **very** imbalanced problem — card fraud — with a Decision Tree.
