"""Pydantic request and response schemas for the EEG detection REST API."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    models_loaded: int
    best_model: str


class ModelInfo(BaseModel):
    name: str
    title: str
    is_best: bool
    threshold: float
    best_params: dict[str, float | int]
    metrics: dict[str, float]


class SampleInfo(BaseModel):
    id: str
    name: str
    description: str
    filename: str
    n_samples: int
    duration_sec: float
    n_windows: int
    mode: Literal["single", "multiple"]


class PreprocessRecordsRequest(BaseModel):
    records: list[dict[str, float]] = Field(
        ...,
        description="Chronological raw EEG rows (>=128 samples) with AF3..AF4 or V1..V14 keys.",
    )


class PredictRecordsRequest(BaseModel):
    records: list[dict[str, float]] = Field(
        ...,
        description="Chronological raw EEG rows (>=128 samples) with AF3..AF4 or V1..V14 keys.",
    )
    model_name: str | None = Field(
        default=None,
        description="Model identifier (logreg, svm, knn, tree, rf, hgb). Defaults to best model.",
    )


class PreprocessResponse(BaseModel):
    channels: list[str]
    sampling_rate_hz: int
    n_samples: int
    duration_sec: float
    n_windows: int
    mode: Literal["single", "multiple"]
    has_ground_truth: bool = False
    true_closed_intervals: list[list[float]] = []
    time_sec: list[float]
    raw_signals: dict[str, list[float]]
    processed_signals: dict[str, list[float]]


class WindowPrediction(BaseModel):
    window_index: int
    start_sample: int
    end_sample: int
    start_sec: float
    end_sec: float
    probability_open: float
    probability_closed: float
    predicted_class: int
    predicted_label: str


class PredictionSummary(BaseModel):
    mean_probability_closed: float
    predicted_class: int
    predicted_label: str
    closed_windows: int
    open_windows: int


class EvaluationMetrics(BaseModel):
    precision: float
    accuracy: float
    f1_score: float
    kappa: float


class PredictionResponse(BaseModel):
    model: str
    model_title: str
    threshold: float
    n_samples: int
    n_windows: int
    summary: PredictionSummary
    evaluation_metrics: EvaluationMetrics | None = None
    predictions: list[WindowPrediction]
