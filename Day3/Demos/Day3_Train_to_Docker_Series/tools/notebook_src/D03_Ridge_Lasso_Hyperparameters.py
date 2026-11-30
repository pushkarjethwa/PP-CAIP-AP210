# %% [markdown]
# # D03 · Ridge & Lasso — overfitting, hyperparameters and cross-validation
#
# **Business question:** a new valuation team has only **300 valuations**. To be "smart" they create lots of
# extra features (size², size × floor, ...). Will the model still work on new apartments?
#
# | | |
# |---|---|
# | **Task** | Regression (price in AED) |
# | **Algorithms** | Linear Regression vs **Ridge** vs **Lasso** (regularised regression) |
# | **Metrics** | R², MAE, MAPE |
# | **New today** | Overfitting · parameters vs **hyperparameters** · **cross-validation** · `GridSearchCV` · validation curve |

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import make_column_transformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data

# %%
df = pd.read_csv("data/dubai_apartments.csv")
numeric = ["size_sqft", "bedrooms", "building_age_years", "floor", "furnished", "distance_to_metro_km"]
categorical = ["community", "view"]

# %% [markdown]
# ## 2 · Split: only 300 rows to learn from
# We keep the other 5,700 apartments as a big, honest test set.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    df[numeric + categorical], df["valuation_aed"], train_size=300, random_state=42)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# %% [markdown]
# ## 3 · Many features: polynomial features
# `PolynomialFeatures(degree=3)` adds squares, cubes and combinations (size², size × floor, ...).

# %%
def make_model(regressor):
    prepare = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), categorical),
        (make_pipeline(StandardScaler(), PolynomialFeatures(degree=3, include_bias=False)), numeric),
    )
    pipeline = make_pipeline(prepare, StandardScaler(), regressor)   # scale so the penalty is fair
    return TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)

plain = make_model(LinearRegression()).fit(X_train, y_train)
n_features = len(plain.regressor_[-1].coef_)
print(f"{n_features} features learned from only {len(X_train)} apartments")

# %% [markdown]
# ## 4 · Spot the overfitting: train score vs test score

# %%
def scores(model):
    return {"R2 train": r2_score(y_train, model.predict(X_train)),
            "R2 test": r2_score(y_test, model.predict(X_test))}

pd.DataFrame({"Linear Regression": scores(plain)})

# %% [markdown]
# Train R² is near-perfect, but test R² is **negative** — worse than just predicting the average price!
# The model **memorised** the 300 apartments (noise included) and makes wild predictions for some new ones.
# That is **overfitting**.
#
# ## 5 · The fix: regularisation
# * **Ridge** adds a penalty for **big weights** → weights shrink towards 0.
# * **Lasso** adds a penalty that pushes useless weights to **exactly 0** → it also selects features.
#
# The penalty strength is called **`alpha`**.
#
# | | Who decides? | Examples |
# |---|---|---|
# | **Parameter** | learned by `fit()` from the data | the weights `coef_`, `intercept_` |
# | **Hyperparameter** | chosen by **us** before training | `alpha`, `degree`, `max_depth`, `k` |
#
# ## 6 · Choose `alpha` with cross-validation (never with the test set!)
# **5-fold cross-validation:** split the 300 training rows into 5 parts. Train on 4 parts, score on the 5th,
# and repeat 5 times. The average score tells us how well each `alpha` generalises — test set untouched.
#
# `GridSearchCV` does this for every `alpha` in the list (9 values × 5 folds = 45 fits).
# The name `regressor__ridge__alpha` means: *inside `regressor`, the step `ridge`, the setting `alpha`*.

# %%
ridge_search = GridSearchCV(
    make_model(Ridge()),
    param_grid={"regressor__ridge__alpha": [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]},
    cv=5, scoring="r2", return_train_score=True,
)
ridge_search.fit(X_train, y_train)
print("Best alpha:", ridge_search.best_params_, "| cross-validated R2:", round(ridge_search.best_score_, 3))

# %% [markdown]
# ### Chart: the validation curve
# * Small `alpha` (left): almost no penalty → great on training folds, worse on validation folds = **overfitting**.
# * Large `alpha` (right): too much penalty → bad on both = **underfitting**.
# * The best `alpha` is in between.

# %%
results = pd.DataFrame(ridge_search.cv_results_)
alphas = results["param_regressor__ridge__alpha"]

plt.figure(figsize=(7, 4))
plt.plot(alphas, results["mean_train_score"], "o-", label="training folds")
plt.plot(alphas, results["mean_test_score"], "o-", label="validation folds")
plt.axvline(ridge_search.best_params_["regressor__ridge__alpha"], color="gray", linestyle="--", label="best alpha")
plt.xscale("log")
plt.xlabel("alpha (penalty strength)")
plt.ylabel("R2")
plt.title("Ridge: choosing alpha with 5-fold cross-validation")
plt.legend()
plt.show()

# %% [markdown]
# ## 7 · Lasso: same idea, plus automatic feature selection

# %%
lasso_search = GridSearchCV(
    make_model(Lasso(max_iter=50_000)),
    param_grid={"regressor__lasso__alpha": [0.0003, 0.001, 0.003, 0.01, 0.03]},
    cv=5, scoring="r2",
)
lasso_search.fit(X_train, y_train)

lasso = lasso_search.best_estimator_
kept = int((lasso.regressor_[-1].coef_ != 0).sum())
print("Best alpha:", lasso_search.best_params_, "| cross-validated R2:", round(lasso_search.best_score_, 3))
print(f"Lasso kept {kept} of {n_features} features and set the other {n_features - kept} weights to 0")

# %% [markdown]
# ## 8 · Final check on the test set

# %%
models = {"Linear Regression": plain, "Ridge (best alpha)": ridge_search.best_estimator_, "Lasso (best alpha)": lasso}

comparison = pd.DataFrame({
    name: {**scores(model),
           "MAE (AED)": mean_absolute_error(y_test, model.predict(X_test)),
           "MAPE": mean_absolute_percentage_error(y_test, model.predict(X_test)),
           "features used": int((model.regressor_[-1].coef_ != 0).sum())}
    for name, model in models.items()
})
comparison

# %% [markdown]
# ### Chart: regularisation shrinks the weights
# Each bar is the total size of the weights. Smaller weights = a calmer, less "memorising" model.

# %%
total_weight = {name: np.abs(model.regressor_[-1].coef_).sum() for name, model in models.items()}
pd.Series(total_weight).plot.bar(figsize=(6, 3.5), rot=0, title="Sum of |weights| (log scale)", logy=True)
plt.show()

# %% [markdown]
# ## 9 · Pick the winner **by cross-validation score**, then save
# We choose using the CV score, *not* the test score — the test set is only for the final report.

# %%
best = max([ridge_search, lasso_search], key=lambda search: search.best_score_)
print("Winner:", type(best.best_estimator_.regressor_[-1]).__name__, best.best_params_)
joblib.dump(best.best_estimator_, "models/d03_apartment_price_regularised.joblib")

# %% [markdown]
# ## 10 · Deploy in Docker (port 8003)

# %%
docker("build --quiet -t day3-d03 --build-arg MODEL_FILE=models/d03_apartment_price_regularised.joblib .")
docker("rm --force day3-d03")
docker("run --detach --name day3-d03 -p 127.0.0.1:8003:8000 day3-d03")
wait_until_ready("http://127.0.0.1:8003")

# %% [markdown]
# ## 11 · Send a prediction request

# %%
apartment = {
    "community": "Downtown Dubai",
    "view": "Park_or_Golf",
    "size_sqft": 1500,
    "bedrooms": 2,
    "building_age_years": 3,
    "floor": 25,
    "furnished": 0,
    "distance_to_metro_km": 0.5,
}
requests.post("http://127.0.0.1:8003/predict", json=apartment).json()

# %% [markdown]
# ## Recap
# * **Overfitting** = great on training data, worse on new data. Spot it by comparing train vs validation/test.
# * **Parameters** are learned (weights); **hyperparameters** are chosen by us (`alpha`).
# * **Cross-validation** chooses hyperparameters without touching the test set. `GridSearchCV` automates it.
# * **Ridge** shrinks weights; **Lasso** shrinks *and* drops features.
#
# **Next — D04:** a completely different algorithm family — **trees** — to forecast ATM cash.
