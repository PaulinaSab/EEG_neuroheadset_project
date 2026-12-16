"""Window segmentation, 98-feature extraction, and Lasso stability selection."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ALPHA_BAND,
    BLOCK_SIZE,
    CHANNELS,
    FS,
    GUARD_SIZE,
    LASSO_C,
    LASSO_K,
    LASSO_REPEATS,
    STEP_SIZE,
    WINDOW_SIZE,
)

_EPS = 1e-12


def create_labeled_windows(
    df: pd.DataFrame,
    window: int = WINDOW_SIZE,
    step: int = STEP_SIZE,
    guard: int = GUARD_SIZE,
    block_size: int = BLOCK_SIZE,
) -> pd.DataFrame:
    """Segment labeled EEG recordings into overlapping windows grouped into blocks."""
    targets = df["target"].to_numpy()
    changes = [0]
    for i in range(1, len(targets)):
        if targets[i] != targets[i - 1]:
            changes.append(i)
    changes.append(len(targets))

    windows = []
    block = 0
    for k in range(len(changes) - 1):
        start = changes[k]
        end = changes[k + 1]
        label = int(targets[start])

        if start > 0:
            start += guard
        if end < len(targets):
            end -= guard

        position = 0
        w_start = start
        while w_start + window <= end:
            windows.append(
                {
                    "target": label,
                    "start": w_start,
                    "end": w_start + window,
                    "segment": k,
                    "block": block + position // block_size,
                    "position": position,
                }
            )
            position += 1
            w_start += step

        if position > 0:
            block += (position - 1) // block_size + 1

    return pd.DataFrame(windows)


def create_inference_windows(
    n_samples: int,
    window: int = WINDOW_SIZE,
    step: int = STEP_SIZE,
) -> pd.DataFrame:
    """Create sliding inference windows for an unlabeled EEG recording."""
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}.")
    if n_samples < window:
        raise ValueError(f"Need at least {window} samples for windowing, got {n_samples}.")

    windows = []
    w_start = 0
    idx = 0
    while w_start + window <= n_samples:
        w_end = w_start + window
        windows.append(
            {
                "window_index": idx,
                "start": w_start,
                "end": w_end,
                "start_sec": w_start / FS,
                "end_sec": w_end / FS,
            }
        )
        idx += 1
        w_start += step

    return pd.DataFrame(windows)


def extract_window_features(
    clean_signal: pd.DataFrame,
    windows_df: pd.DataFrame,
    selected_features: list[str] | None = None,
) -> pd.DataFrame:
    """Extract all 98 time/frequency EEG features per window (optionally subsetted)."""
    if windows_df.empty:
        raise ValueError("windows_df is empty; cannot extract features.")

    window_len = int(windows_df["end"].iloc[0] - windows_df["start"].iloc[0])
    freqs = np.fft.rfftfreq(window_len, d=1.0 / FS)
    alpha_low, alpha_high = ALPHA_BAND
    in_alpha = (freqs >= alpha_low) & (freqs <= alpha_high)

    starts = windows_df["start"].to_numpy(dtype=int)
    ends = windows_df["end"].to_numpy(dtype=int)
    n_windows = len(windows_df)

    table = pd.DataFrame(index=windows_df.index)
    spectra = np.zeros((n_windows, len(CHANNELS), len(freqs)))

    for j, col in enumerate(CHANNELS):
        col_values = clean_signal[col].to_numpy(dtype=float)
        log_stds = []
        skews = []
        kurtoses = []
        mobilities = []
        complexities = []

        for k in range(n_windows):
            x = col_values[starts[k] : ends[k]]

            std_val = float(x.std())
            log_stds.append(float(np.log(std_val if std_val > 0 else _EPS)))
            skew_val = float(skew(x))
            kurt_val = float(kurtosis(x))
            skews.append(0.0 if np.isnan(skew_val) else skew_val)
            kurtoses.append(0.0 if np.isnan(kurt_val) else kurt_val)

            dx = np.diff(x)
            ddx = np.diff(dx)
            x_var = float(x.var())
            dx_var = float(dx.var())
            ddx_var = float(ddx.var())
            mobility = float(np.sqrt(dx_var / x_var)) if x_var > 0 else 0.0
            complexity = (
                float(np.sqrt(ddx_var / dx_var) / mobility)
                if dx_var > 0 and mobility > 0
                else 0.0
            )
            mobilities.append(mobility)
            complexities.append(complexity)

            power = np.abs(np.fft.rfft(x - x.mean())) ** 2
            total_power = float(power.sum())
            if total_power > 0:
                spectra[k, j] = power / total_power
            else:
                spectra[k, j] = np.full(len(freqs), 1.0 / len(freqs))

        table[f"{col}_log_std"] = log_stds
        table[f"{col}_skew"] = skews
        table[f"{col}_kurtosis"] = kurtoses
        table[f"{col}_mobility"] = mobilities
        table[f"{col}_complexity"] = complexities

    for j, col in enumerate(CHANNELS):
        entropy_values = []
        for k in range(n_windows):
            p = spectra[k, j]
            p = p[p > 0]
            entropy_values.append(float(-(p * np.log2(p)).sum()))
        table[f"{col}_entropy"] = entropy_values

    for j, col in enumerate(CHANNELS):
        band_power = spectra[:, j, in_alpha].sum(axis=1)
        band_power = np.where(band_power > 0, band_power, _EPS)
        table[f"{col}_alpha"] = np.log(band_power)

    if selected_features is not None:
        missing = [f for f in selected_features if f not in table.columns]
        if missing:
            raise ValueError(f"Requested features not found in extracted table: {missing}")
        return table[selected_features]

    return table


def _make_l1_logreg(C: float) -> LogisticRegression:
    """Build L1 LogisticRegression compatible across scikit-learn versions."""
    try:
        return LogisticRegression(
            l1_ratio=1.0,
            solver="liblinear",
            alpha=1.0 / C,
            max_iter=5000,
        )
    except TypeError:
        return LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=C,
            max_iter=5000,
        )


def select_lasso_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    k: int = LASSO_K,
    n_repeats: int = LASSO_REPEATS,
    C: float = LASSO_C,
) -> tuple[list[str], dict[str, float]]:
    """Run Lasso stability selection (10 x 3-fold CV) and return top-k features."""
    selection_counts = pd.Series(0, index=X_train.columns, dtype=float)
    fits = 0

    for repeat in range(n_repeats):
        repeat_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=repeat)
        for train_idx, _valid_idx in repeat_cv.split(X_train, y_train, groups_train):
            lasso_fold = make_pipeline(StandardScaler(), _make_l1_logreg(C=C))
            lasso_fold.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            selection_counts += (lasso_fold[-1].coef_.ravel() != 0).astype(float)
            fits += 1

    selection_frequency = (selection_counts / fits).sort_values(ascending=False)
    top_k = list(selection_frequency.head(k).index)
    freq_dict = {str(name): float(val) for name, val in selection_frequency.items()}
    return top_k, freq_dict
