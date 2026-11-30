# Day 3 · From data to a model running in Docker (11 demos)

Eleven short Jupyter notebooks for learners who are new to ML. Every demo follows **the same path**:

`import cleaned data → split → baseline → train → tune → evaluate + charts → save → docker build/run → POST /predict`

Each demo adds new ideas (algorithm, metrics, hyperparameters, charts) on top of the previous one.
By the end, **eleven models run side by side** on `127.0.0.1:8001` … `127.0.0.1:8011`.
D01–D04 are regression; D05–D11 are classification (D05 and D06 are the gentle start).

## The series

| # | Notebook | Use case | Task | Algorithm | New metrics | Hyperparameters / tuning | Charts | Port |
|---|---|---|---|---|---|---|---|---|
| D01 | Linear Regression | Apartment price | Regression | LinearRegression | MAE, MSE, RMSE, R² | (parameters: `coef_`, `intercept_`) | scatter, predicted vs actual | 8001 |
| D02 | Pipeline + encoding + log target | Apartment price | Regression | LinearRegression in a Pipeline | MAPE | — | bar, histograms, residuals, % effects | 8002 |
| D03 | Ridge & Lasso | Apartment price (300 rows) | Regression | Ridge, Lasso | train vs test R² | `alpha` · 5-fold CV · `GridSearchCV` | validation curve, weight size | 8003 |
| D04 | Trees & Forest | ATM cash forecast | Regression (time series) | DecisionTreeRegressor, RandomForestRegressor | vs naive forecast | `max_depth` · `TimeSeriesSplit` · `RandomizedSearchCV` | time line, depth curve, forecast, importance | 8004 |
| D05 | **First classifier** | Credit-card offer: will the customer say yes? | Binary | DecisionTreeClassifier | accuracy vs baseline | `max_depth` · 5-fold CV | class bar, scatter, tree diagram, depth curve | 8005 |
| D06 | **Confusion matrix** | Card offer (D05's model) | Binary | D05's tree + `FixedThresholdClassifier` | TN/FP/FN/TP → accuracy, precision, recall, specificity, F1 **by hand** | threshold as a business choice | confusion matrix, normalised (rows / columns), 3 thresholds side by side, matrix of the **live API** | 8006 |
| D07 | Logistic Regression | Credit default | Binary | LogisticRegression | full metric set + ROC-AUC, log loss | `C` · threshold | bar, weights, confusion matrix, precision/recall vs threshold | 8007 |
| D08 | k-Nearest Neighbours | Customer churn | Binary | KNeighborsClassifier | ROC curve, AUC | `k` · scaling | bars, k curve, ROC curves | 8008 |
| D09 | Decision Tree | Card fraud (0.4%) | Binary, imbalanced | DecisionTreeClassifier | PR curve, average precision, balanced accuracy, cost | `max_depth`, `min_samples_leaf`, `class_weight` · cost-based threshold | tree diagram, PR curve, cost curve, confusion matrix | 8009 |
| D10 | Random Forest | Fraud alert budget | Binary, imbalanced | RandomForestClassifier | precision/recall/lift @ 1%, gains | `max_depth`, `min_samples_leaf`, `max_features` · reading `cv_results_` | importance (2 ways), cumulative gains | 8010 |
| D11 | Multiclass capstone | Risk grade A–E | Multiclass | 4 algorithms compared → LogisticRegression | macro-F1, weighted-F1, per-class report, log loss | model comparison by CV · `C` | leaderboard, 5×5 confusion matrix, class probabilities | 8011 |

Allow about 15–20 minutes per demo live. **Run them in order:** D06 loads the model that D05 saves, and D10 loads the model that D09 saves.

## Before class (once)

1. Start **Docker Desktop** (Linux containers).
2. Use the course environment (Python 3.13). From the courseware root:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   On a fresh machine: `py -3.13 -m venv .venv`, then `pip install -r requirements.txt` from this folder.
3. Open this folder in Jupyter / VS Code and run **D01** once. The first `docker build` downloads Python packages
   (about 1 minute). Every later build takes seconds.

> The scikit-learn version in the notebook environment **must match** `serving/requirements.txt` (1.9.1).
> A model saved with one version may not load in another.

## What is in the folder

```
D01_….ipynb … D11_….ipynb   the demos (outputs already included, so you can preview them)
data/                       6 cleaned CSV files (made by tools/prepare_data.py)
models/                     saved models appear here when you run the demos
serving/app.py              the tiny FastAPI app that runs inside every container (about 40 lines)
Dockerfile                  one recipe for all demos: Python + app.py + ONE model file
helpers.py                  docker() and wait_until_ready(), so notebooks can drive Docker
tools/                      trainer-only: data preparation + notebook builder
```

### The model API (same for every demo)

| Endpoint | Returns |
|---|---|
| `GET /` | algorithm name and the list of features it expects |
| `GET /health` | `{"status": "ok"}` |
| `POST /predict` | regression: `{"prediction": 1689598.04}` · classification: `{"prediction": 1, "probabilities": {"0": 0.55, "1": 0.45}}` |
| `GET /docs` | interactive page to try requests in the browser |

Send the features as a flat JSON object; text values stay text (`"community": "Dubai Marina"`) because the
saved Pipeline does its own encoding. A missing feature returns **422** with a clear message (shown in D01).

### The three Docker commands in each notebook

```python
docker("build --quiet -t day3-d01 --build-arg MODEL_FILE=models/d01_apartment_price.joblib .")
docker("rm --force day3-d01")                                    # remove an old run of this demo
docker("run --detach --name day3-d01 -p 127.0.0.1:8001:8000 day3-d01")
```

The same request from PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/predict -ContentType "application/json" -Body '{"size_sqft":1200,"bedrooms":2,"building_age_years":5,"floor":12,"furnished":1,"distance_to_metro_km":0.8}'
```

## After class: stop all eleven containers

```powershell
docker ps -q --filter name=day3- | ForEach-Object { docker rm --force $_ }
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Docker command failed. Is Docker Desktop running?` | Start Docker Desktop, wait for "Engine running", re-run the cell. |
| `port is already allocated` | Another program uses that port. Stop it, or change `8001` in the run command and URLs. |
| `The API did not start` | `docker logs day3-d05` (use the demo's number) usually shows a version mismatch: align scikit-learn with `serving/requirements.txt`. |
| D06: `No such file … d05_card_offer_tree.joblib` | Run D05 first. |
| D10: `No such file … d09_fraud_tree.joblib` | Run D09 first. |
| Each request takes ~2 seconds | Use `127.0.0.1`, not `localhost`: on Windows `localhost` tries IPv6 first and waits before falling back. |
| Build is slow the first time | Normal: it installs the packages once, then reuses the cached layer. |

## For the trainer: rebuilding

```powershell
python tools/prepare_data.py                 # re-cut the cleaned CSVs from the course data
python tools/build_notebooks.py              # regenerate notebooks from tools/notebook_src/*.py
python tools/build_notebooks.py --run        # ...and execute them all (Docker must be running, about 3 min)
```

Edit the `.py` files in `tools/notebook_src/` (`# %%` = code cell, `# %% [markdown]` = text cell), then rebuild.

All data is synthetic; Horizon Gulf Bank is fictional. The cost figures in D09 are illustrative.
`card_offer_campaign.csv` (D05–D06) is generated by `tools/prepare_data.py` so the yes / no signal is clear for a first classifier.
