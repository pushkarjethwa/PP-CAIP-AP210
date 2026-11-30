# %% [markdown]
# # D04 · Decision Tree & Random Forest regression — forecast tomorrow's ATM cash
#
# **Business question:** how much cash will customers withdraw from our ATM network **tomorrow**?
# Too little = empty ATMs and angry customers. Too much = idle cash that costs money.
#
# | | |
# |---|---|
# | **Task** | Regression on **time-series** data (forecasting) |
# | **Algorithms** | Decision Tree Regressor → **Random Forest** Regressor |
# | **Metrics** | MAE, RMSE, MAPE, R² |
# | **New today** | Time-based split · naive forecast baseline · tree depth (under/overfitting) · `TimeSeriesSplit` · `RandomizedSearchCV` · feature importance |

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, validation_curve, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error, r2_score

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data
# One row = one day. The "lag" columns were built on Day 1: they only use values known **before** the day starts.

# %%
df = pd.read_csv("data/atm_cash.csv", parse_dates=["date"])
df.tail()

# %% [markdown]
# ## 2 · Look at the data: a line chart over time

# %%
plt.figure(figsize=(11, 3.5))
plt.plot(df["date"], df["withdrawal_aed"] / 1e6, linewidth=0.6)
plt.axvspan(pd.Timestamp("2025-01-01"), df["date"].max(), color="orange", alpha=0.2, label="test period (2025)")
plt.ylabel("AED million per day")
plt.title("Daily ATM withdrawals - weekly rhythm, paydays and Ramadan")
plt.legend()
plt.show()

# %% [markdown]
# ## 3 · Split by TIME, never at random
# In real life we train on the past and predict the future. So: train = 2019–2024, test = 2025.
# (A random split would let the model "peek" at future days — that is **data leakage**.)

# %%
features = ["is_weekend", "is_payday_window", "is_ramadan",
            "cash_yesterday", "cash_same_day_last_week", "cash_avg_last_7_days"]
target = "withdrawal_aed"

train = df[df["date"] < "2025-01-01"]
test = df[df["date"] >= "2025-01-01"]
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
print("Train days:", len(train), "| Test days:", len(test))

# %% [markdown]
# ## 4 · Baseline: the naive forecast
# "Tomorrow will be like the same weekday last week." No ML needed — our model must beat this.

# %%
def regression_metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": root_mean_squared_error(y_true, y_pred),
            "MAPE": mean_absolute_percentage_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)}

naive_forecast = X_test["cash_same_day_last_week"]
pd.DataFrame({"Naive (same day last week)": regression_metrics(y_test, naive_forecast)})

# %% [markdown]
# ## 5 · A Decision Tree: a flowchart of yes/no questions
# A tree asks questions like *"cash_yesterday > 9.1 million?"* and predicts the average of the matching days.
#
# Its key **hyperparameter** is `max_depth` (how many questions in a row):
# * too shallow → too simple → **underfitting**
# * too deep → memorises the training days → **overfitting**
#
# We test depths with **`TimeSeriesSplit`** — cross-validation that respects time
# (always train on earlier days, validate on later days).

# %%
depths = [1, 2, 3, 4, 6, 8, 10, 15, 20]
time_cv = TimeSeriesSplit(n_splits=5)

train_scores, valid_scores = validation_curve(
    DecisionTreeRegressor(random_state=42), X_train, y_train,
    param_name="max_depth", param_range=depths, cv=time_cv, scoring="neg_mean_absolute_error")

plt.figure(figsize=(7, 4))
plt.plot(depths, -train_scores.mean(axis=1) / 1e6, "o-", label="training folds")
plt.plot(depths, -valid_scores.mean(axis=1) / 1e6, "o-", label="validation folds")
plt.xlabel("max_depth")
plt.ylabel("MAE (AED million) - lower is better")
plt.title("Tree depth: underfitting (left) vs overfitting (right)")
plt.legend()
plt.show()

# %%
best_depth = depths[valid_scores.mean(axis=1).argmax()]
tree = DecisionTreeRegressor(max_depth=best_depth, random_state=42).fit(X_train, y_train)
print("Best max_depth:", best_depth)

# %% [markdown]
# ## 6 · Random Forest: many trees vote together
# A forest trains hundreds of trees, each on a random sample of days and features, then **averages** them.
# Averaging cancels out the mistakes of single trees → more accurate and more stable.
#
# More hyperparameters now, so we use **`RandomizedSearchCV`**: instead of trying *every* combination (grid search),
# it tries 10 random combinations — much faster, usually almost as good.

# %%
search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions={
        "n_estimators": [100, 200, 300],        # number of trees
        "max_depth": [5, 10, 20, None],         # depth of each tree
        "min_samples_leaf": [1, 3, 5, 10],      # minimum days in a leaf
        "max_features": [0.5, 1.0],             # share of features each split may look at
    },
    n_iter=10, cv=time_cv, scoring="neg_mean_absolute_error", random_state=42,
)
search.fit(X_train, y_train)
forest = search.best_estimator_
print("Best settings:", search.best_params_)

# %% [markdown]
# ## 7 · Evaluate on 2025 (the test period)

# %%
pd.DataFrame({
    "Naive (same day last week)": regression_metrics(y_test, naive_forecast),
    f"Decision Tree (depth {best_depth})": regression_metrics(y_test, tree.predict(X_test)),
    "Random Forest (tuned)": regression_metrics(y_test, forest.predict(X_test)),
})

# %% [markdown]
# The forest cuts the error of the naive forecast roughly in **three** (MAPE ≈ 13% → ≈ 4%).
#
# ### Chart: forecast vs actual for the last 60 days

# %%
last = test.tail(60)
plt.figure(figsize=(11, 3.8))
plt.plot(last["date"], last[target] / 1e6, "k-", label="actual")
plt.plot(last["date"], last["cash_same_day_last_week"] / 1e6, ":", label="naive forecast")
plt.plot(last["date"], forest.predict(last[features]) / 1e6, "-", label="random forest")
plt.ylabel("AED million")
plt.title("Last 60 days of the test period")
plt.legend()
plt.show()

# %% [markdown]
# ### Chart: feature importance — what does the forest rely on?

# %%
importance = pd.Series(forest.feature_importances_, index=features).sort_values()
importance.plot.barh(figsize=(6, 3), title="Random Forest feature importance")
plt.show()

# %% [markdown]
# ## 8 · Save the forest

# %%
joblib.dump(forest, "models/d04_atm_cash_forest.joblib")

# %% [markdown]
# ## 9 · Deploy in Docker (port 8004)

# %%
docker("build --quiet -t day3-d04 --build-arg MODEL_FILE=models/d04_atm_cash_forest.joblib .")
docker("rm --force day3-d04")
docker("run --detach --name day3-d04 -p 127.0.0.1:8004:8000 day3-d04")
wait_until_ready("http://127.0.0.1:8004")

# %% [markdown]
# ## 10 · Ask for tomorrow's forecast
# Tomorrow is a payday-window weekday. We send what we know tonight.

# %%
tomorrow = {
    "is_weekend": 0,
    "is_payday_window": 1,
    "is_ramadan": 0,
    "cash_yesterday": 8_900_000,
    "cash_same_day_last_week": 8_400_000,
    "cash_avg_last_7_days": 8_100_000,
}
forecast = requests.post("http://127.0.0.1:8004/predict", json=tomorrow).json()
print(f"Load the ATMs with about AED {forecast['prediction']:,.0f}")

# %% [markdown]
# ## Recap
# * Time-series: **split by time**, and use **`TimeSeriesSplit`** for cross-validation.
# * Always beat a **naive forecast** first.
# * A tree's `max_depth` controls under- vs overfitting. A **Random Forest** averages many trees.
# * **RandomizedSearchCV** tunes many hyperparameters quickly. **Feature importance** shows what the model uses.
#
# **Next — D05:** from predicting numbers to predicting **yes / no**: classification.
