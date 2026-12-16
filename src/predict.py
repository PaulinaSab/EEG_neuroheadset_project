"""REST-ready inference functions for raw EEG time-series prediction."""

from functools import lru_cache
import json
from pathlib import Path
from typing import IO

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score

from src.config import (
    CHANNELS,
    CLASS_LABELS,
    FS,
    ICA_FILENAME,
    METADATA_FILENAME,
    MODEL_NAMES,
    MODEL_TITLES,
    MODELS_DIR,
    STEP_SIZE,
    WINDOW_SIZE,
)
from src.features import create_inference_windows, extract_window_features
from src.preprocessing import load_ica, normalize_eeg_dataframe, transform_signal


def _extract_target_labels(df_raw: pd.DataFrame) -> list[int] | None:
    """Return binary ground-truth labels (0=open, 1=closed) if present in df_raw."""
    if "target" in df_raw.columns:
        targets = pd.to_numeric(df_raw["target"], errors="coerce")
        if targets.isna().any():
            return None
        return targets.astype(int).tolist()
    if "Class" in df_raw.columns:
        classes = pd.to_numeric(df_raw["Class"], errors="coerce")
        if classes.isna().any():
            return None
        return (classes.astype(int) - 1).tolist()
    return None


def _extract_true_closed_intervals(df_raw: pd.DataFrame) -> tuple[bool, list[list[float]]]:
    """Extract contiguous ground-truth eyes-closed intervals (in seconds) if labeled."""
    labels = _extract_target_labels(df_raw)
    if labels is None:
        return False, []

    intervals: list[list[float]] = []
    in_closed = False
    start = 0
    for idx, val in enumerate(labels):
        if val == 1 and not in_closed:
            start = idx
            in_closed = True
        elif val != 1 and in_closed:
            intervals.append([round(start / FS, 4), round(idx / FS, 4)])
            in_closed = False
    if in_closed:
        intervals.append([round(start / FS, 4), round(len(labels) / FS, 4)])
    return True, intervals


def _compute_window_metrics(
    labels: list[int] | None,
    predictions: list[dict],
) -> dict[str, float] | None:
    """Compute precision, accuracy, F1-score, and Cohen's kappa when ground truth exists."""
    if labels is None or not predictions:
        return None

    y_true = [
        1 if np.mean(labels[p["start_sample"] : p["end_sample"]]) >= 0.5 else 0
        for p in predictions
    ]
    y_pred = [int(p["predicted_class"]) for p in predictions]

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    kappa_val = cohen_kappa_score(y_true, y_pred)
    kappa = 0.0 if np.isnan(kappa_val) else float(kappa_val)

    return {
        "precision": precision,
        "accuracy": accuracy,
        "f1_score": f1,
        "kappa": kappa,
    }


class EEGPredictor:
    """Loads persisted ICA + 6 optimized models and predicts from raw EEG signals."""

    def __init__(self, models_dir: Path | str = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        meta_path = self.models_dir / METADATA_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found at {meta_path}. Run 'python -m src.train' first."
            )

        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata: dict = json.load(f)

        ica_path = self.models_dir / self.metadata.get("ica_file", ICA_FILENAME)
        if not ica_path.exists():
            raise FileNotFoundError(f"ICA preprocessor not found at {ica_path}.")
        self.ica = load_ica(ica_path)

        self.models: dict = {}
        for name, info in self.metadata["models"].items():
            model_path = self.models_dir / info["model_file"]
            if not model_path.exists():
                raise FileNotFoundError(f"Saved model '{name}' not found at {model_path}.")
            self.models[name] = joblib.load(model_path)

        self.selected_features: list[str] = list(self.metadata["selected_features"])
        self.best_model_name: str = str(self.metadata["best_model"])
        self.window_size: int = int(self.metadata.get("window_size", WINDOW_SIZE))

    def list_models(self) -> list[dict]:
        """Return metadata, thresholds, and validation/test metrics for all 6 models."""
        items = []
        for name in MODEL_NAMES:
            if name not in self.metadata["models"]:
                continue
            info = self.metadata["models"][name]
            items.append(
                {
                    "name": name,
                    "title": info.get("title", MODEL_TITLES.get(name, name)),
                    "is_best": name == self.best_model_name,
                    "threshold": float(info["threshold"]),
                    "best_params": dict(info["best_params"]),
                    "metrics": dict(info["metrics"]),
                }
            )
        return items

    def get_metadata(self) -> dict:
        """Return a JSON-serializable copy of the saved training metadata."""
        return json.loads(json.dumps(self.metadata))

    def _resolve_model(self, model_name: str | None) -> str:
        resolved = self.best_model_name if model_name is None else model_name
        if resolved not in self.models:
            raise ValueError(
                f"Unknown model '{resolved}'. Available models: {list(self.models.keys())}."
            )
        return resolved

    def preprocess_signals(
        self,
        df_raw: pd.DataFrame,
        step: int = STEP_SIZE,
    ) -> dict:
        """Normalize raw EEG and run ICA + 0.5 Hz high-pass filtering for visualization."""
        df_eeg = normalize_eeg_dataframe(df_raw, min_rows=self.window_size)
        clean_signal = transform_signal(df_eeg, self.ica)
        windows_df = create_inference_windows(
            n_samples=len(clean_signal),
            window=self.window_size,
            step=step,
        )
        n_samples = int(len(df_eeg))
        n_windows = int(len(windows_df))
        has_ground_truth, true_closed_intervals = _extract_true_closed_intervals(df_raw)

        return {
            "channels": list(CHANNELS),
            "sampling_rate_hz": int(FS),
            "n_samples": n_samples,
            "duration_sec": round(n_samples / FS, 4),
            "n_windows": n_windows,
            "mode": "single" if n_windows == 1 else "multiple",
            "has_ground_truth": has_ground_truth,
            "true_closed_intervals": true_closed_intervals,
            "time_sec": [round(i / FS, 5) for i in range(n_samples)],
            "raw_signals": {
                col: [round(float(v), 4) for v in df_eeg[col]] for col in CHANNELS
            },
            "processed_signals": {
                col: [round(float(v), 4) for v in clean_signal[col]] for col in CHANNELS
            },
        }

    def preprocess_and_extract(
        self,
        df_raw: pd.DataFrame,
        step: int = STEP_SIZE,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Run ICA + high-pass filtering, windowing, and Lasso-20 feature extraction."""
        clean_signal = transform_signal(df_raw, self.ica)
        windows_df = create_inference_windows(
            n_samples=len(clean_signal),
            window=self.window_size,
            step=step,
        )
        features_df = extract_window_features(
            clean_signal=clean_signal,
            windows_df=windows_df,
            selected_features=self.selected_features,
        )
        return windows_df, features_df

    def _score_model(
        self,
        model_name: str,
        windows_df: pd.DataFrame,
        features_df: pd.DataFrame,
        threshold: float | None = None,
    ) -> dict:
        """Run inference for a single model on already-extracted features."""
        model = self.models[model_name]
        model_info = self.metadata["models"][model_name]
        active_threshold = (
            float(model_info["threshold"]) if threshold is None else float(threshold)
        )
        if not 0.0 <= active_threshold <= 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {active_threshold}.")

        probs = model.predict_proba(features_df)[:, 1]
        predictions = []
        closed_count = 0

        for idx, prob in enumerate(probs):
            prob_closed = float(prob)
            pred_class = 1 if prob_closed >= active_threshold else 0
            closed_count += pred_class
            win_row = windows_df.iloc[idx]
            predictions.append(
                {
                    "window_index": int(win_row["window_index"]),
                    "start_sample": int(win_row["start"]),
                    "end_sample": int(win_row["end"]),
                    "start_sec": float(win_row["start_sec"]),
                    "end_sec": float(win_row["end_sec"]),
                    "probability_open": float(1.0 - prob_closed),
                    "probability_closed": prob_closed,
                    "predicted_class": int(pred_class),
                    "predicted_label": CLASS_LABELS[pred_class],
                }
            )

        n_windows = len(predictions)
        mean_prob_closed = float(probs.mean())
        summary_class = 1 if mean_prob_closed >= active_threshold else 0

        return {
            "model": model_name,
            "model_title": model_info.get("title", MODEL_TITLES.get(model_name, model_name)),
            "threshold": active_threshold,
            "summary": {
                "mean_probability_closed": mean_prob_closed,
                "predicted_class": int(summary_class),
                "predicted_label": CLASS_LABELS[summary_class],
                "closed_windows": int(closed_count),
                "open_windows": int(n_windows - closed_count),
            },
            "predictions": predictions,
        }

    def predict_dataframe(
        self,
        df_raw: pd.DataFrame,
        model_name: str | None = None,
        step: int = STEP_SIZE,
        threshold: float | None = None,
    ) -> dict:
        """Preprocess a raw EEG DataFrame and predict eyes open/closed with one model."""
        resolved_model = self._resolve_model(model_name)
        windows_df, features_df = self.preprocess_and_extract(df_raw, step=step)
        scored = self._score_model(
            model_name=resolved_model,
            windows_df=windows_df,
            features_df=features_df,
            threshold=threshold,
        )
        labels = _extract_target_labels(df_raw)
        evaluation_metrics = _compute_window_metrics(labels, scored["predictions"])
        return {
            "model": scored["model"],
            "model_title": scored["model_title"],
            "threshold": scored["threshold"],
            "n_samples": int(len(df_raw)),
            "n_windows": int(len(windows_df)),
            "summary": scored["summary"],
            "evaluation_metrics": evaluation_metrics,
            "predictions": scored["predictions"],
        }

    def predict_all_models(
        self,
        df_raw: pd.DataFrame,
        step: int = STEP_SIZE,
    ) -> dict:
        """Preprocess raw EEG once and run predictions across all 6 saved models."""
        windows_df, features_df = self.preprocess_and_extract(df_raw, step=step)
        per_model = {}
        for name in MODEL_NAMES:
            if name in self.models:
                per_model[name] = self._score_model(
                    model_name=name,
                    windows_df=windows_df,
                    features_df=features_df,
                    threshold=None,
                )

        return {
            "n_samples": int(len(df_raw)),
            "n_windows": int(len(windows_df)),
            "best_model": self.best_model_name,
            "models": per_model,
        }

    def predict_from_records(
        self,
        records: list[dict],
        model_name: str | None = None,
        step: int = STEP_SIZE,
        threshold: float | None = None,
    ) -> dict:
        """Predict from JSON-like list of sample dicts (e.g., REST request body)."""
        if not isinstance(records, list) or not records:
            raise ValueError("records must be a non-empty list of channel dictionaries.")
        df_raw = pd.DataFrame.from_records(records)
        return self.predict_dataframe(
            df_raw=df_raw,
            model_name=model_name,
            step=step,
            threshold=threshold,
        )

    def predict_from_csv(
        self,
        csv_source: Path | str | IO,
        model_name: str | None = None,
        step: int = STEP_SIZE,
        threshold: float | None = None,
    ) -> dict:
        """Predict from a CSV file path or file-like stream (e.g., uploaded REST file)."""
        df_raw = pd.read_csv(csv_source)
        return self.predict_dataframe(
            df_raw=df_raw,
            model_name=model_name,
            step=step,
            threshold=threshold,
        )


@lru_cache(maxsize=4)
def get_predictor(models_dir: str | Path = MODELS_DIR) -> EEGPredictor:
    """Return a cached EEGPredictor instance for fast repeated REST calls."""
    return EEGPredictor(models_dir=models_dir)


def list_models(models_dir: str | Path = MODELS_DIR) -> list[dict]:
    """List all 6 saved models and their thresholds/metrics."""
    return get_predictor(str(models_dir)).list_models()


def get_metadata(models_dir: str | Path = MODELS_DIR) -> dict:
    """Return saved training metadata."""
    return get_predictor(str(models_dir)).get_metadata()


def predict_from_dataframe(
    df_raw: pd.DataFrame,
    model_name: str | None = None,
    step: int = STEP_SIZE,
    threshold: float | None = None,
    models_dir: str | Path = MODELS_DIR,
) -> dict:
    """Convenience REST helper: predict from a raw EEG DataFrame."""
    return get_predictor(str(models_dir)).predict_dataframe(
        df_raw=df_raw,
        model_name=model_name,
        step=step,
        threshold=threshold,
    )


def predict_from_records(
    records: list[dict],
    model_name: str | None = None,
    step: int = STEP_SIZE,
    threshold: float | None = None,
    models_dir: str | Path = MODELS_DIR,
) -> dict:
    """Convenience REST helper: predict from a list of sample dicts."""
    return get_predictor(str(models_dir)).predict_from_records(
        records=records,
        model_name=model_name,
        step=step,
        threshold=threshold,
    )


def predict_from_csv(
    csv_source: Path | str | IO,
    model_name: str | None = None,
    step: int = STEP_SIZE,
    threshold: float | None = None,
    models_dir: str | Path = MODELS_DIR,
) -> dict:
    """Convenience REST helper: predict from a CSV file path or uploaded stream."""
    return get_predictor(str(models_dir)).predict_from_csv(
        csv_source=csv_source,
        model_name=model_name,
        step=step,
        threshold=threshold,
    )


def predict_all_models(
    df_raw: pd.DataFrame,
    step: int = STEP_SIZE,
    models_dir: str | Path = MODELS_DIR,
) -> dict:
    """Convenience REST helper: run all 6 saved models on one raw EEG DataFrame."""
    return get_predictor(str(models_dir)).predict_all_models(
        df_raw=df_raw,
        step=step,
    )


def preprocess_signals(
    df_raw: pd.DataFrame,
    step: int = STEP_SIZE,
    models_dir: str | Path = MODELS_DIR,
) -> dict:
    """Convenience REST helper: return raw and ICA/high-pass processed 14-channel signals."""
    return get_predictor(str(models_dir)).preprocess_signals(
        df_raw=df_raw,
        step=step,
    )
