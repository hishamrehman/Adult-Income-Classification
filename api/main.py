"""api/main.py - REST API that serves the saved Adult Income model with FastAPI.

Endpoints
---------
GET  /            health check: is the API up and is the model loaded?
GET  /model-info  test metrics, top-5 features and the allowed input values (used by the UI)
POST /predict     body = one person's 12 raw features (JSON) -> prediction + probability (JSON)
GET  /docs        interactive documentation generated automatically by FastAPI (Swagger UI)

Run locally (from the Question_3/answer folder):
    uvicorn api.main:app --reload --port 8000
"""
import json
import os
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

# The saved pipeline refers to income_features.add_derived_features, so the project root
# (the folder containing income_features.py) must be importable before joblib.load().
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import income_features as F  # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", PROJECT_ROOT / "models"))
model = joblib.load(MODEL_DIR / "best_model.joblib")                 # loaded once at start-up
metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text())
ALLOWED = metadata["inputs"]["categorical"]                          # valid values per categorical field
THRESHOLD = metadata.get("decision_threshold", 0.5)

app = FastAPI(
    title="Adult Income Prediction API",
    description="Predicts whether a person's income exceeds $50K/year (UCI Adult census data).",
    version="1.0.0",
)


class PersonFeatures(BaseModel):
    """The 12 raw inputs. Numeric ranges are checked by Pydantic; categorical values are
    checked against the categories seen during training (see `validate_categories`)."""
    age: int = Field(..., ge=17, le=100, examples=[45])
    workclass: str = Field(..., examples=["Private"])
    education: str = Field(..., examples=["Masters"])
    marital_status: str = Field(..., examples=["Married-civ-spouse"])
    occupation: str = Field(..., examples=["Exec-managerial"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: Literal["Male", "Female"] = Field(..., examples=["Male"])
    capital_gain: int = Field(0, ge=0, le=100000, examples=[0])
    capital_loss: int = Field(0, ge=0, le=5000, examples=[0])
    hours_per_week: int = Field(..., ge=1, le=99, examples=[50])
    native_country: str = Field(..., examples=["United-States"])

    @model_validator(mode="after")
    def validate_categories(self):
        errors = [f"{field}='{getattr(self, field)}' is not one of {ALLOWED[field]}"
                  for field in ALLOWED if getattr(self, field) not in ALLOWED[field]]
        if errors:
            raise ValueError("; ".join(errors))
        return self


class Prediction(BaseModel):
    prediction: Literal[">50K", "<=50K"]
    label: int = Field(..., description="1 = income > $50K, 0 = income <= $50K")
    probability_gt_50k: float = Field(..., description="model's estimated probability of > $50K")
    threshold: float
    model_name: str


@app.get("/")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_name": metadata["model_name"]}


@app.get("/model-info")
def model_info():
    return {k: metadata[k] for k in ["model_name", "final_estimator", "selection_rule", "test_metrics",
                                     "test_set_size", "top_features", "inputs", "decision_threshold"]}


@app.post("/predict", response_model=Prediction)
def predict(person: PersonFeatures):
    # One-row DataFrame with the columns in the order the pipeline was trained on.
    row = pd.DataFrame([person.model_dump()])[F.RAW_INPUT_COLUMNS]
    try:
        proba = float(model.predict_proba(row)[0, 1])
    except Exception as exc:                                  # unexpected model error -> HTTP 500 with reason
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {exc}") from exc
    label = int(proba >= THRESHOLD)
    return Prediction(prediction=">50K" if label else "<=50K", label=label,
                      probability_gt_50k=round(proba, 4), threshold=THRESHOLD,
                      model_name=metadata["model_name"])
