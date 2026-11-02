"""FastAPI app that serves the wine classifier.

Run (from inside Lab3):
    uvicorn src.main:app --reload
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from src.data import FEATURES
from src.predict import load_model, predict
from src.train import MODEL_PATH

MAX_BATCH_SIZE = 100

# First sample of the Wine dataset (class: cultivar_1). Shown as the example in /docs
EXAMPLE_SAMPLE = {
    "alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
    "magnesium": 127, "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28,
    "proanthocyanins": 2.29, "color_intensity": 5.64, "hue": 1.04,
    "od280_od315_of_diluted_wines": 3.92, "proline": 1065,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup instead of from disk on every request
    path = Path(os.getenv("MODEL_PATH", MODEL_PATH))
    app.state.model = load_model(path) if path.exists() else None
    yield


app = FastAPI(
    title="Wine Classifier API",
    version="1.0.0",
    description="Predicts which of 3 grape cultivars a wine comes from, using 13 results of its chemical analysis.",
    lifespan=lifespan,
)


class WineSample(BaseModel):
    """Chemical analysis of one wine. All values must be zero or positive"""
    alcohol: float = Field(ge=0, description="Alcohol content (% by volume)")
    malic_acid: float = Field(ge=0, description="Malic acid (g/L)")
    ash: float = Field(ge=0, description="Ash (g/L)")
    alcalinity_of_ash: float = Field(ge=0, description="Alkalinity of ash")
    magnesium: float = Field(ge=0, description="Magnesium (mg/L)")
    total_phenols: float = Field(ge=0, description="Total phenols")
    flavanoids: float = Field(ge=0, description="Flavanoids")
    nonflavanoid_phenols: float = Field(ge=0, description="Nonflavanoid phenols")
    proanthocyanins: float = Field(ge=0, description="Proanthocyanins")
    color_intensity: float = Field(ge=0, description="Color intensity")
    hue: float = Field(ge=0, description="Hue")
    od280_od315_of_diluted_wines: float = Field(ge=0, description="OD280/OD315 of diluted wines")
    proline: float = Field(ge=0, description="Proline (mg/L)")

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_SAMPLE]}}


class Prediction(BaseModel):
    label: int
    class_name: str
    confidence: float
    probabilities: Dict[str, float]


class BatchRequest(BaseModel):
    samples: List[WineSample] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class BatchResponse(BaseModel):
    count: int
    predictions: List[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfo(BaseModel):
    model_type: str
    version: str
    trained_at: str
    features: List[str]
    classes: List[str]
    metrics: Dict[str, float]


def _get_model(request: Request) -> dict:
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run `python -m src.train` and restart the server.",
        )
    return model


def _to_row(sample: WineSample) -> List[float]:
    # The model expects features in the training order, not the JSON order
    return [getattr(sample, name) for name in FEATURES]


@app.get("/")
def root():
    return {"message": "Wine Classifier API", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    loaded = request.app.state.model is not None
    return HealthResponse(status="healthy" if loaded else "model_missing", model_loaded=loaded)


@app.get("/model/info", response_model=ModelInfo)
def model_info(request: Request):
    bundle = _get_model(request)
    return ModelInfo(**{k: v for k, v in bundle.items() if k != "model"})


# Plain `def` (not async): scikit-learn is CPU-bound, so FastAPI runs these in a thread pool
@app.post("/predict", response_model=Prediction)
def predict_one(sample: WineSample, request: Request):
    return predict(_get_model(request), [_to_row(sample)])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request):
    predictions = predict(_get_model(request), [_to_row(s) for s in batch.samples])
    return BatchResponse(count=len(predictions), predictions=predictions)
