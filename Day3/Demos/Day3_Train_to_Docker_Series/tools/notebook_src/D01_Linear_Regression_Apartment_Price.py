# %% [markdown]
# # D01 · Linear Regression — what is this apartment worth?
#
# **Business question:** the mortgage team wants a quick price estimate for a Dubai apartment before the valuer visits.
#
# | | |
# |---|---|
# | **Task** | Regression: predict a **number** (price in AED) |
# | **Algorithm** | Linear Regression |
# | **Metrics** | MAE, MSE, RMSE, R² |
# | **New today** | The full workflow we repeat in **every** demo |
#
# **The workflow**
#
# `1 Import data → 2 Look at it → 3 Split → 4 Baseline → 5 Train → 6 Evaluate → 7 Save → 8 Deploy in Docker → 9 Send a request`

# %%
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import requests

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

from helpers import docker, wait_until_ready

pd.options.display.float_format = "{:,.2f}".format   # show 1234567.8 as 1,234,567.80

# %% [markdown]
# ## 1 · Import the cleaned data
# The data is already cleaned (Day 1): no missing values, no typing errors. One row = one apartment valuation.

# %%
df = pd.read_csv("data/dubai_apartments.csv")
print(df.shape)          # (rows, columns)
df.head()

# %% [markdown]
# ## 2 · Look at the data with a chart
# Before any ML: is there a pattern a model could learn?

# %%
plt.figure(figsize=(7, 4))
plt.scatter(df["size_sqft"], df["valuation_aed"] / 1e6, s=5, alpha=0.3)
plt.xlabel("Size (sq ft)")
plt.ylabel("Price (AED million)")
plt.title("Bigger apartments cost more - roughly a straight line")
plt.show()

# %% [markdown]
# ## 3 · Choose features (X) and target (y), then split
# * **Features** = what we know when we make the prediction. Today we use only the **number** columns.
#   (Text columns like `community` need encoding — that is D02.)
# * **Target** = what we want to predict.
# * **Split**: the model learns from the **train** set. The **test** set is kept hidden until the very end,
#   so we can check the model on apartments it has never seen.

# %%
features = ["size_sqft", "bedrooms", "building_age_years", "floor", "furnished", "distance_to_metro_km"]
target = "valuation_aed"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# %% [markdown]
# ## 4 · Baseline — the "no-ML" answer
# A baseline always predicts the **average price**. Our model is only useful if it beats this.

# %%
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
print(f"The baseline predicts AED {baseline.predict(X_test)[0]:,.0f} for every apartment")

# %% [markdown]
# ## 5 · Train the model
# `fit()` = learning. Linear Regression finds the best straight-line formula:
#
# `price = intercept + w1 × size + w2 × bedrooms + ...`

# %%
model = LinearRegression()
model.fit(X_train, y_train)

# %% [markdown]
# ### Parameters = what the model **learned** from the data
# The weights (`coef_`) and the `intercept_` are **parameters**. Nobody typed them in — `fit()` found them.
# (Settings that **we** choose before training are **hyperparameters** — see D03.)

# %%
print(f"Intercept: AED {model.intercept_:,.0f}")
pd.Series(model.coef_, index=features).to_frame("AED change for +1 unit")

# %% [markdown]
# Read it like this: *one extra square foot adds about AED 1,200 to the price*, if everything else stays the same.

# %% [markdown]
# ## 6 · Evaluate on the test set
# | Metric | Meaning | Good is |
# |---|---|---|
# | **MAE** | average size of the error, in AED | low |
# | **MSE** | average of the *squared* errors (AED²) — punishes big misses | low |
# | **RMSE** | √MSE, back in AED | low |
# | **R²** | share of the price differences the model explains (1 = perfect, 0 = no better than the average) | close to 1 |

# %%
def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }

results = pd.DataFrame({
    "Baseline (average)": regression_metrics(y_test, baseline.predict(X_test)),
    "Linear Regression - train": regression_metrics(y_train, model.predict(X_train)),
    "Linear Regression - test": regression_metrics(y_test, model.predict(X_test)),
})
results

# %% [markdown]
# * The model beats the baseline (lower MAE, R² well above 0). ✅
# * Train and test scores are close → no overfitting.
# * But R² ≈ 0.44 — more than half of the price differences are unexplained. *Location is missing!* → D02.
#
# ### Chart: predicted vs actual
# Perfect predictions sit on the red line.

# %%
y_pred = model.predict(X_test)

plt.figure(figsize=(5, 5))
plt.scatter(y_test / 1e6, y_pred / 1e6, s=6, alpha=0.4)
plt.plot([0, 8], [0, 8], color="red", label="perfect prediction")
plt.xlabel("Actual price (AED million)")
plt.ylabel("Predicted price (AED million)")
plt.title("Linear Regression on the test set")
plt.legend()
plt.show()

# %% [markdown]
# ## 7 · Save the trained model to a file
# `joblib` writes the trained model (with all its learned parameters) to disk.

# %%
joblib.dump(model, "models/d01_apartment_price.joblib")

# %% [markdown]
# ## 8 · Deploy: run the model in a local Docker container
# | Command | What it does |
# |---|---|
# | `docker build` | packs Python + the small API in `serving/app.py` + **our model file** into an **image** |
# | `docker rm --force` | removes an old container from a previous run of this demo (if any) |
# | `docker run` | starts a **container** from the image. `-p 127.0.0.1:8001:8000` = port 8001 on **this laptop only** → port 8000 inside the container |
#
# *The first build downloads Python packages (about 1 minute). Later builds take seconds.*

# %%
docker("build --quiet -t day3-d01 --build-arg MODEL_FILE=models/d01_apartment_price.joblib .")
docker("rm --force day3-d01")
docker("run --detach --name day3-d01 -p 127.0.0.1:8001:8000 day3-d01")
wait_until_ready("http://localhost:8001")

# %% [markdown]
# ## 9 · Send a prediction request
# The model now lives **outside** the notebook. Any app can call it over HTTP with JSON.

# %%
requests.get("http://localhost:8001/").json()      # what does the API expect?

# %%
apartment = {
    "size_sqft": 1200,
    "bedrooms": 2,
    "building_age_years": 5,
    "floor": 12,
    "furnished": 1,
    "distance_to_metro_km": 0.8,
}

response = requests.post("http://localhost:8001/predict", json=apartment)
print("Status code:", response.status_code)
response.json()

# %% [markdown]
# **Check:** the container gives the same answer as the model in the notebook.

# %%
print(f"Notebook model predicts: AED {model.predict(pd.DataFrame([apartment]))[0]:,.0f}")

# %% [markdown]
# **What if the request is wrong?** The API refuses it with a clear message (status 422).

# %%
bad_request = {"size_sqft": 1200}
response = requests.post("http://localhost:8001/predict", json=bad_request)
print(response.status_code, response.json())

# %% [markdown]
# **Try it yourself**
# * Browser: open <http://localhost:8001/docs> → `POST /predict` → *Try it out*.
# * PowerShell:
# ```powershell
# Invoke-RestMethod -Method Post -Uri http://localhost:8001/predict -ContentType "application/json" `
#   -Body '{"size_sqft":1200,"bedrooms":2,"building_age_years":5,"floor":12,"furnished":1,"distance_to_metro_km":0.8}'
# ```
#
# ## Recap
# * Regression predicts a number. **Linear Regression** learns one weight per feature (its **parameters**).
# * Always compare with a **baseline**, and judge the model on the **test** set.
# * MAE / RMSE are in AED; R² says how much of the variation we explain.
# * Deploy = **save** model → **build** image → **run** container → **POST** JSON → get a prediction.
#
# **Next — D02:** add location (text columns) and fix the skewed price.
