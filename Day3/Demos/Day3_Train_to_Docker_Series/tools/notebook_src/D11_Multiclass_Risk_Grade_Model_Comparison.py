# %% [markdown]
# # D11 · Multiclass classification — predict the risk grade A to E (capstone)
#
# **Business question:** assign every loan application a **risk grade** from A (safest) to E (riskiest),
# so the bank can price the loan.
#
# | | |
# |---|---|
# | **Task** | **Multiclass** classification: 5 classes |
# | **Algorithms** | Logistic Regression · kNN · Decision Tree · Random Forest — compared head to head |
# | **Metrics** | Accuracy · **macro-F1** · **weighted-F1** · log loss · per-class report · 5 × 5 confusion matrix |
# | **New today** | Multiclass metrics · comparing algorithms with cross-validation · data leakage check |

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report, ConfusionMatrixDisplay

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data (same applications as D07)

# %%
df = pd.read_csv("data/credit_applications.csv")
df.head()

# %% [markdown]
# ## 2 · Look at the data — two charts

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
df["risk_grade"].value_counts().sort_index().plot.bar(ax=left, rot=0, title="Applications per grade")
with_score = df[df["has_aecb_score"] == 1]
with_score.boxplot(column="aecb_score", by="risk_grade", ax=right, grid=False)
right.set_title("Credit-bureau score by grade")
fig.suptitle("")
plt.show()

# %% [markdown]
# * The classes are **unequal**: many A's, fewer D's and E's.
# * Better bureau scores → better grades, but the boxes overlap → this is not an easy problem.
#
# ## 3 · Features, target — and a **leakage** check
# `default_12m` is known only **12 months after** the loan is granted. Using it to predict the grade
# *at application time* would be cheating (**data leakage**), so we drop it.

# %%
categorical = ["product", "employment_type", "employer_category"]
numeric = ["salary_transfer", "months_at_employer", "monthly_salary_aed", "loan_amount_aed",
           "debt_burden_ratio", "has_aecb_score", "aecb_score",
           "num_prior_delinquencies_24m", "num_bureau_inquiries_6m"]

X = df[categorical + numeric]          # NOT default_12m
y = df["risk_grade"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# %% [markdown]
# ## 4 · Multiclass metrics in one minute
# For each grade we get its own precision, recall and F1. Then we average:
# * **macro-F1** = simple average over the 5 grades → every grade counts equally (rare E's matter!)
# * **weighted-F1** = average weighted by how many applications each grade has → dominated by A
#
# ## 5 · Compare four algorithms with 5-fold cross-validation
# Same preparation for all (one-hot + scaling), same folds, same metric (macro-F1).

# %%
def make_model(classifier):
    prepare = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), categorical),
        (StandardScaler(), numeric),
    )
    return make_pipeline(prepare, classifier)

candidates = {
    "Logistic Regression": make_model(LogisticRegression(max_iter=2000)),
    "kNN (k=25)": make_model(KNeighborsClassifier(n_neighbors=25)),
    "Decision Tree (depth 8)": make_model(DecisionTreeClassifier(max_depth=8, random_state=42)),
    "Random Forest": make_model(RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                       random_state=42, n_jobs=-1)),
}

leaderboard = pd.Series({name: cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro").mean()
                         for name, model in candidates.items()}).sort_values()
leaderboard.to_frame("cross-validated macro-F1")

# %%
leaderboard.plot.barh(figsize=(6, 3), title="Model comparison (5-fold CV, macro-F1)")
plt.xlabel("macro-F1")
plt.show()

# %% [markdown]
# The simplest model can win! The grade is built from a fairly *linear* risk score, which suits Logistic Regression.
#
# ## 6 · Tune the winner's hyperparameter
# For Logistic Regression: `C` (regularisation, see D07). For multiclass it learns **one set of weights per grade**.

# %%
winner_name = leaderboard.idxmax()
print("Winner:", winner_name)

search = GridSearchCV(make_model(LogisticRegression(max_iter=2000)),
                      param_grid={"logisticregression__C": [0.1, 1, 10, 100]},
                      cv=5, scoring="f1_macro")
search.fit(X_train, y_train)
model = search.best_estimator_
print("Best C:", search.best_params_, "| CV macro-F1:", round(search.best_score_, 3))

# %% [markdown]
# Tip: if the best value sits at the **edge** of the grid (here the largest `C`), try a wider grid next time.

# %% [markdown]
# ## 7 · Final evaluation on the test set

# %%
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

pd.Series({
    "accuracy": accuracy_score(y_test, y_pred),
    "macro-F1": f1_score(y_test, y_pred, average="macro"),
    "weighted-F1": f1_score(y_test, y_pred, average="weighted"),
    "log loss": log_loss(y_test, y_prob, labels=model.classes_),
}).to_frame("test score")

# %% [markdown]
# ### Per-class report
# *support* = how many test applications really have that grade.

# %%
print(classification_report(y_test, y_pred))

# %% [markdown]
# ### Chart: the 5 × 5 confusion matrix
# Rows = true grade, columns = predicted grade. `normalize="true"` shows each row as percentages
# (= recall per grade). Most mistakes are **one grade off** — much less serious than A ↔ E.

# %%
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true", values_format=".0%", cmap="Blues", ax=ax)
ax.set_title("Risk grade: true vs predicted (row %)")
plt.show()

# %% [markdown]
# ## 8 · Save and deploy in Docker (port 8011)

# %%
joblib.dump(model, "models/d11_risk_grade_multiclass.joblib")

docker("build --quiet -t day3-d11 --build-arg MODEL_FILE=models/d11_risk_grade_multiclass.joblib .")
docker("rm --force day3-d11")
docker("run --detach --name day3-d11 -p 127.0.0.1:8011:8000 day3-d11")
wait_until_ready("http://127.0.0.1:8011")

# %% [markdown]
# ## 9 · Grade a new applicant — the API returns all 5 probabilities

# %%
applicant = {
    "product": "Personal_Loan",
    "employment_type": "Government",
    "employer_category": "Government",
    "salary_transfer": 1,
    "months_at_employer": 60,
    "monthly_salary_aed": 32000,
    "loan_amount_aed": 250000,
    "debt_burden_ratio": 0.30,
    "has_aecb_score": 1,
    "aecb_score": 780,
    "num_prior_delinquencies_24m": 0,
    "num_bureau_inquiries_6m": 1,
}
answer = requests.post("http://127.0.0.1:8011/predict", json=applicant).json()
print("Predicted grade:", answer["prediction"])

pd.Series(answer["probabilities"]).plot.bar(figsize=(5, 3), rot=0, title="Probability of each grade")
plt.show()

# %% [markdown]
# ## 10 · All eleven models are now running side by side

# %%
docker("ps --filter name=day3- --format {{.Names}}->{{.Ports}}")

# %% [markdown]
# **Clean up** after class (stops and removes all eleven containers) — uncomment and run:

# %%
# for n in range(1, 12):
#     docker(f"rm --force day3-d{n:02d}")

# %% [markdown]
# ## Recap of the whole series
# | Demo | Task | Algorithm | Key ideas |
# |---|---|---|---|
# | D01 | Regression | Linear Regression | workflow, baseline, MAE/MSE/RMSE/R², parameters |
# | D02 | Regression | Linear Regression + Pipeline | one-hot encoding, log target, MAPE, residuals |
# | D03 | Regression | Ridge & Lasso | overfitting, hyperparameters, cross-validation, GridSearchCV |
# | D04 | Regression (time series) | Decision Tree & Random Forest | time split, naive baseline, TimeSeriesSplit, RandomizedSearchCV |
# | D05 | Binary | Decision Tree | classes, baseline, predict vs predict_proba, accuracy, max_depth |
# | D06 | Binary | D05's tree + threshold | confusion matrix, TN/FP/FN/TP, metrics by hand, threshold moves the matrix |
# | D07 | Binary | Logistic Regression | scaling, C, full metric set, ROC-AUC, log loss, threshold table |
# | D08 | Binary | kNN | scaling, choosing k, ROC curve & AUC |
# | D09 | Binary, imbalanced | Decision Tree | PR curve, AP, class_weight, cost-based threshold |
# | D10 | Binary, imbalanced | Random Forest | ensembles, feature importance, lift & gains at a budget |
# | D11 | Multiclass | 4 algorithms compared | macro/weighted F1, 5 × 5 confusion matrix, leakage |
#
# Every model followed the same path: **data → split → train → evaluate → save → Docker → request**.
