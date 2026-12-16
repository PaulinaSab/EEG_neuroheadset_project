"""FastAPI application serving the EEG preprocessing/prediction REST API and web GUI."""

from contextlib import asynccontextmanager
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
import pandas as pd

from api.schemas import (
    HealthResponse,
    ModelInfo,
    PredictRecordsRequest,
    PredictionResponse,
    PreprocessRecordsRequest,
    PreprocessResponse,
    SampleInfo,
)
from api.shiny_ui import create_shiny_app
from src.config import FS, SAMPLES_DIR, STEP_SIZE, TEST_DATA_PATH, WINDOW_SIZE
from src.features import create_inference_windows
from src.predict import EEGPredictor, get_predictor

PRESAVED_SAMPLES = [
    {
        "id": "sample_open_1s",
        "name": "Single Observation — Eyes Open (1s)",
        "description": "Held-out 1-second snippet (128 samples) from test block 11.",
        "path": SAMPLES_DIR / "sample_open_1s.csv",
    },
    {
        "id": "sample_closed_1s",
        "name": "Single Observation — Eyes Closed (1s)",
        "description": "Held-out 1-second snippet (128 samples) from test block 12.",
        "path": SAMPLES_DIR / "sample_closed_1s.csv",
    },
    {
        "id": "test_data",
        "name": "Multiple Observations — Held-out Test Split",
        "description": "Full 30% held-out test set (4,032 samples across 10 test blocks).",
        "path": TEST_DATA_PATH,
    },
]
_SAMPLE_LOOKUP = {item["id"]: item for item in PRESAVED_SAMPLES}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload saved ICA and all 6 classification models at startup."""
    get_predictor()
    yield


app = FastAPI(
    title="EEG Eyes Open/Closed Detection API",
    description=(
        "Preprocesses 14-channel Emotiv EPOC EEG signals (ICA + 0.5 Hz high-pass filter), "
        "extracts Lasso-20 window features, and predicts eyes open/closed state."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _read_uploaded_csv(contents: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes into a DataFrame or raise HTTP 422."""
    if not contents:
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty.")
    try:
        return pd.read_csv(io.BytesIO(contents))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid CSV file: {exc}") from exc


def _load_sample_dataframe(sample_id: str) -> pd.DataFrame:
    """Load a pre-saved sample CSV by ID or raise HTTP 404."""
    sample = _SAMPLE_LOOKUP.get(sample_id)
    if sample is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown sample '{sample_id}'. Available: {list(_SAMPLE_LOOKUP.keys())}.",
        )
    path: Path = sample["path"]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Sample file not found: {path.name}")
    return pd.read_csv(path)


def _run_preprocess(predictor: EEGPredictor, df_raw: pd.DataFrame) -> dict:
    try:
        return predictor.preprocess_signals(df_raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _run_predict(
    predictor: EEGPredictor,
    df_raw: pd.DataFrame,
    model_name: str | None,
) -> dict:
    try:
        return predictor.predict_dataframe(
            df_raw=df_raw,
            model_name=model_name,
            threshold=None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and loaded model summary."""
    predictor = get_predictor()
    return HealthResponse(
        status="ok",
        models_loaded=len(predictor.models),
        best_model=predictor.best_model_name,
    )


@app.get("/api/models", response_model=list[ModelInfo], tags=["Models"])
def get_models() -> list[dict]:
    """List all 6 saved models, their fixed Youden thresholds, and validation/test metrics."""
    return get_predictor().list_models()


@app.get("/api/samples", response_model=list[SampleInfo], tags=["Samples"])
def get_samples() -> list[dict]:
    """List pre-saved held-out single and multiple observation EEG datasets."""
    items = []
    for entry in PRESAVED_SAMPLES:
        path: Path = entry["path"]
        if not path.exists():
            continue
        df_sample = pd.read_csv(path)
        n_samples = int(len(df_sample))
        n_windows = int(
            len(create_inference_windows(n_samples, window=WINDOW_SIZE, step=STEP_SIZE))
        )
        items.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "description": entry["description"],
                "filename": path.name,
                "n_samples": n_samples,
                "duration_sec": round(n_samples / FS, 4),
                "n_windows": n_windows,
                "mode": "single" if n_windows == 1 else "multiple",
            }
        )
    return items


@app.post("/api/preprocess", response_model=PreprocessResponse, tags=["Preprocessing"])
def preprocess_records(payload: PreprocessRecordsRequest) -> dict:
    """Validate JSON EEG records and return raw + ICA/high-pass processed 14-channel signals."""
    if not payload.records:
        raise HTTPException(status_code=422, detail="records must be a non-empty list.")
    df_raw = pd.DataFrame.from_records(payload.records)
    return _run_preprocess(get_predictor(), df_raw)


@app.post("/api/preprocess/csv", response_model=PreprocessResponse, tags=["Preprocessing"])
async def preprocess_csv(file: UploadFile = File(...)) -> dict:
    """Upload a raw EEG CSV file and return raw + processed 14-channel signals."""
    df_raw = _read_uploaded_csv(await file.read())
    return _run_preprocess(get_predictor(), df_raw)


@app.post(
    "/api/preprocess/sample/{sample_id}",
    response_model=PreprocessResponse,
    tags=["Preprocessing"],
)
def preprocess_sample(sample_id: str) -> dict:
    """Load a pre-saved held-out sample and return raw + processed 14-channel signals."""
    df_raw = _load_sample_dataframe(sample_id)
    return _run_preprocess(get_predictor(), df_raw)


@app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_records(payload: PredictRecordsRequest) -> dict:
    """Predict eyes open/closed from raw EEG JSON records using the chosen model's fixed Youden threshold."""
    if not payload.records:
        raise HTTPException(status_code=422, detail="records must be a non-empty list.")
    df_raw = pd.DataFrame.from_records(payload.records)
    return _run_predict(get_predictor(), df_raw, payload.model_name)


@app.post("/api/predict/csv", response_model=PredictionResponse, tags=["Prediction"])
async def predict_csv(
    request: Request,
    file: UploadFile = File(...),
    model_name: str | None = Form(default=None),
) -> dict:
    """Predict eyes open/closed from an uploaded raw EEG CSV file."""
    chosen_model = model_name or request.query_params.get("model_name")
    df_raw = _read_uploaded_csv(await file.read())
    return _run_predict(get_predictor(), df_raw, chosen_model)


@app.post(
    "/api/predict/sample/{sample_id}",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict_sample(
    sample_id: str,
    model_name: str | None = Query(
        default=None,
        description="Model identifier (logreg, svm, knn, tree, rf, hgb). Defaults to best model.",
    ),
) -> dict:
    """Predict eyes open/closed on a pre-saved held-out EEG sample."""
    df_raw = _load_sample_dataframe(sample_id)
    return _run_predict(get_predictor(), df_raw, model_name)


app.mount("/", create_shiny_app(app))
