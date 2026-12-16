"""EEG neuroheadset signal preprocessing, feature extraction, training, and inference."""

from src.config import CHANNELS, CLASS_LABELS, FS, MODEL_NAMES, MODEL_TITLES, STEP_SIZE, WINDOW_SIZE
from src.predict import (
    EEGPredictor,
    get_metadata,
    get_predictor,
    list_models,
    predict_all_models,
    predict_from_csv,
    predict_from_dataframe,
    predict_from_records,
    preprocess_signals,
)

__all__ = [
    "CHANNELS",
    "CLASS_LABELS",
    "EEGPredictor",
    "FS",
    "MODEL_NAMES",
    "MODEL_TITLES",
    "STEP_SIZE",
    "WINDOW_SIZE",
    "get_metadata",
    "get_predictor",
    "list_models",
    "predict_all_models",
    "predict_from_csv",
    "predict_from_dataframe",
    "predict_from_records",
    "preprocess_signals",
]
