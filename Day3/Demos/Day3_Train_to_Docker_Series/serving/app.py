"""A tiny web API that serves ONE trained model from inside a Docker container.

    GET  /         what the model is and which features it needs
    GET  /health   is the API up?
    POST /predict  send one row of features as JSON -> get the prediction back
    GET  /docs     try it in the browser
"""
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

model = joblib.load("/model/model.joblib")       # the file we saved in the notebook
FEATURES = list(model.feature_names_in_)          # the columns the model was trained on

app = FastAPI(title="Horizon Gulf Bank - model API")


def algorithm_name(m):
    """Find the algorithm inside wrappers such as Pipeline or a log-target wrapper."""
    if hasattr(m, "regressor_"):                          # log-target wrapper (D02, D03)
        m = m.regressor_
    if type(m).__name__ == "FixedThresholdClassifier":    # threshold wrapper (D07, D08)
        m = m.estimator_
    if hasattr(m, "steps"):                               # Pipeline: the last step is the algorithm
        m = m.steps[-1][1]
    return type(m).__name__


def plain(value):
    """numpy number -> normal Python number, so it can be sent as JSON."""
    value = value.item() if hasattr(value, "item") else value
    return round(value, 2) if isinstance(value, float) else value


@app.get("/")
def about():
    return {"algorithm": algorithm_name(model), "features": FEATURES, "try_it": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: dict):
    missing = [name for name in FEATURES if name not in features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    row = pd.DataFrame([features])[FEATURES]      # one row, columns in training order
    try:
        answer = {"prediction": plain(model.predict(row)[0])}
        if hasattr(model, "predict_proba"):           # classifiers also return probabilities
            probabilities = model.predict_proba(row)[0]
            answer["probabilities"] = {str(c): round(float(p), 4) for c, p in zip(model.classes_, probabilities)}
    except ValueError as error:                       # e.g. text where a number was expected
        raise HTTPException(status_code=422, detail=str(error))
    return answer
