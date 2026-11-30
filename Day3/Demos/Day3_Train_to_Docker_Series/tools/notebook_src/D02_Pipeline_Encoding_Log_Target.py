# %% [markdown]
# # D02 · Better regression — text columns, pipelines and a log target
#
# **Business question:** same as D01 (apartment price), but D01 ignored **location**. Can we do better?
#
# | | |
# |---|---|
# | **Task** | Regression (price in AED) |
# | **Algorithm** | Linear Regression inside a **Pipeline** |
# | **Metrics** | MAE, RMSE, R², **MAPE** (new) |
# | **New today** | One-hot encoding · Pipeline · log target · residual chart |

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_transformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, root_mean_squared_error, r2_score,
                             mean_absolute_percentage_error, PredictionErrorDisplay)

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.3f}".format

# %% [markdown]
# ## 1 · Import the cleaned data

# %%
df = pd.read_csv("data/dubai_apartments.csv")
df.head()

# %% [markdown]
# ## 2 · Look at the data — two charts
# **Chart 1:** does location matter? (median price per community)

# %%
median_price = df.groupby("community")["valuation_aed"].median().sort_values() / 1e6
median_price.plot.barh(figsize=(7, 4), title="Median price by community (AED million)")
plt.show()

# %% [markdown]
# Yes — a lot! The same apartment costs several times more on the Palm than in International City.
#
# **Chart 2:** prices are **skewed** (a long tail of expensive apartments). The **log** of the price looks like a bell curve,
# which is easier for a linear model.

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
left.hist(df["valuation_aed"] / 1e6, bins=60)
left.set_title("Price (AED million) - skewed")
right.hist(np.log(df["valuation_aed"]), bins=60, color="tab:orange")
right.set_title("log(price) - more symmetric")
plt.show()

# %% [markdown]
# ## 3 · Features, target and split
# Same `random_state=42` as D01 → the **same test apartments**, so we can compare fairly.

# %%
numeric = ["size_sqft", "bedrooms", "building_age_years", "floor", "furnished", "distance_to_metro_km"]
categorical = ["community", "view"]

X = df[numeric + categorical]
y = df["valuation_aed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %% [markdown]
# ## 4 · One-hot encoding: turn text into numbers
# Models only understand numbers. One-hot encoding creates one **0/1 column per category**:

# %%
encoder = OneHotEncoder(sparse_output=False)
example = encoder.fit_transform(df[["view"]].head())
pd.DataFrame(example, columns=encoder.get_feature_names_out(), index=df["view"].head())

# %% [markdown]
# ## 5 · Build a Pipeline = preparation steps + model in ONE object
# * `make_column_transformer`: one-hot encode the text columns, pass the number columns through.
# * `make_pipeline`: preparation → Linear Regression.
#
# Why a pipeline? When we deploy, the API receives **raw** values (`"community": "Dubai Marina"`) and the
# pipeline does the encoding by itself. No preparation code gets lost between the notebook and production.

# %%
def make_model():
    prepare = make_column_transformer(
        (OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
        remainder="passthrough",                     # numbers go through unchanged
    )
    return make_pipeline(prepare, LinearRegression())

pipeline_model = make_model().fit(X_train, y_train)
pipeline_model

# %% [markdown]
# ## 6 · Log target: train on log(price), answer in AED
# `TransformedTargetRegressor` takes `log()` of the price before training and `exp()` after predicting.
# So the model learns **percentage** effects ("a sea view adds +15%") instead of fixed AED amounts.

# %%
log_model = TransformedTargetRegressor(regressor=make_model(), func=np.log, inverse_func=np.exp)
log_model.fit(X_train, y_train)

# %% [markdown]
# ## 7 · Evaluate — compare with D01
# **New metric — MAPE** (Mean Absolute **Percentage** Error): the average error **in %**.
# Easy for business people: *"we are off by 15% on average"*.

# %%
def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),   # 0.15 = 15 %
    }

d01_model = LinearRegression().fit(X_train[numeric], y_train)      # D01 again, for comparison

pd.DataFrame({
    "D01: numbers only": regression_metrics(y_test, d01_model.predict(X_test[numeric])),
    "+ one-hot location": regression_metrics(y_test, pipeline_model.predict(X_test)),
    "+ one-hot + log target": regression_metrics(y_test, log_model.predict(X_test)),
})

# %% [markdown]
# * Adding location: R² jumps from 0.44 to ~0.86. **Good features beat clever algorithms.**
# * The log target halves MAPE (~28% → ~15%), because errors are now proportional to the price.
#
# ### Chart: residuals (residual = actual − predicted)
# A good model has residuals scattered evenly around 0. A **funnel** shape (bigger errors for bigger
# prices) means the model's mistakes depend on the price — the log target fixes most of that.

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
PredictionErrorDisplay.from_predictions(y_test, pipeline_model.predict(X_test), kind="residual_vs_predicted",
                                        ax=left, scatter_kwargs={"alpha": 0.3, "s": 6})
left.set_title("Without log target")
PredictionErrorDisplay.from_predictions(y_test, log_model.predict(X_test), kind="residual_vs_predicted",
                                        ax=right, scatter_kwargs={"alpha": 0.3, "s": 6})
right.set_title("With log target")
plt.show()

# %% [markdown]
# ### Parameters: what did the model learn about location?
# With a log target, `exp(weight) − 1` = the % effect. Compared with the first category
# (*Business Bay*, *Community view*), because we used `drop="first"`.

# %%
linear = log_model.regressor_[-1]                        # the LinearRegression inside the pipeline
names = log_model.regressor_[0].get_feature_names_out()  # column names after one-hot encoding
effect = pd.Series((np.exp(linear.coef_) - 1) * 100, index=names)

effect.filter(like="view").sort_values().plot.barh(figsize=(6, 2.5), title="View: % effect on price")
plt.show()
effect.filter(like="community").sort_values().plot.barh(figsize=(6, 4), title="Community: % effect vs Business Bay")
plt.show()

# %% [markdown]
# ## 8 · Save the whole pipeline (encoding + model + log/exp)

# %%
joblib.dump(log_model, "models/d02_apartment_price_pipeline.joblib")

# %% [markdown]
# ## 9 · Deploy in Docker (port 8002)
# Same three commands as D01 — only the model file, name and port change.

# %%
docker("build --quiet -t day3-d02 --build-arg MODEL_FILE=models/d02_apartment_price_pipeline.joblib .")
docker("rm --force day3-d02")
docker("run --detach --name day3-d02 -p 127.0.0.1:8002:8000 day3-d02")
wait_until_ready("http://127.0.0.1:8002")

# %% [markdown]
# ## 10 · Send prediction requests — now with text values
# The same apartment twice: only the **view** changes.

# %%
apartment = {
    "community": "Dubai Marina",
    "view": "Road",
    "size_sqft": 1200,
    "bedrooms": 2,
    "building_age_years": 5,
    "floor": 12,
    "furnished": 1,
    "distance_to_metro_km": 0.8,
}
road = requests.post("http://127.0.0.1:8002/predict", json=apartment).json()

apartment["view"] = "Sea_or_Marina"
sea = requests.post("http://127.0.0.1:8002/predict", json=apartment).json()

print("Road view:", road)
print("Sea view :", sea)
print(f"Sea view is worth {sea['prediction'] / road['prediction'] - 1:.0%} more")

# %% [markdown]
# Try it in the browser: <http://127.0.0.1:8002/docs>
#
# ## Recap
# * **One-hot encoding** turns text categories into 0/1 columns.
# * A **Pipeline** keeps preparation + model together — exactly what we deploy.
# * A **log target** helps when the target is skewed; read weights as **% effects**.
# * **MAPE** = average % error. **Residual charts** show *where* the model is wrong.
#
# **Next — D03:** what happens with **many** features and **few** rows? Overfitting, Ridge, Lasso and hyperparameters.
