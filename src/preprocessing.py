"""Signal loading, validation, ICA artifact removal, and high-pass filtering."""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from scipy.signal import butter, filtfilt

from src.config import (
    CHANNELS,
    DATA_PATH,
    FS,
    HIGHPASS_FREQ,
    HIGHPASS_ORDER,
    ICA_EXCLUDE,
    ICA_N_COMPONENTS,
    RANDOM_STATE,
    RAW_V_COLUMNS,
    WINDOW_SIZE,
)

mne.set_log_level("ERROR")


def _highpass_filter(signal_array: np.ndarray) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth high-pass filter along axis 0."""
    b, a = butter(HIGHPASS_ORDER, HIGHPASS_FREQ / (FS / 2), btype="high")
    return filtfilt(b, a, signal_array, axis=0)


def _to_mne_raw(df_centered: pd.DataFrame) -> mne.io.RawArray:
    """Wrap mean-centered microvolt EEG channels into an MNE RawArray (in Volts)."""
    info = mne.create_info(ch_names=CHANNELS, sfreq=FS, ch_types="eeg")
    return mne.io.RawArray(df_centered.to_numpy(dtype=float).T * 1e-6, info)


def normalize_eeg_dataframe(
    df_input: pd.DataFrame,
    min_rows: int = WINDOW_SIZE,
) -> pd.DataFrame:
    """Validate and normalize raw EEG input to float columns ordered as CHANNELS.

    Accepts either channel names (AF3..AF4) or OpenML raw names (V1..V14).
    """
    if not isinstance(df_input, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if len(df_input) < min_rows:
        raise ValueError(
            f"At least {min_rows} samples are required for a 1-second window, got {len(df_input)}."
        )

    df_norm = df_input.copy()
    has_named_channels = all(col in df_norm.columns for col in CHANNELS)
    has_raw_v_channels = all(col in df_norm.columns for col in RAW_V_COLUMNS)

    if not has_named_channels:
        if has_raw_v_channels:
            rename_map = dict(zip(RAW_V_COLUMNS, CHANNELS))
            df_norm = df_norm.rename(columns=rename_map)
        else:
            missing = [col for col in CHANNELS if col not in df_norm.columns]
            raise ValueError(
                f"Missing required EEG channel columns: {missing}. "
                f"Expected {CHANNELS} or {RAW_V_COLUMNS}."
            )

    df_eeg = df_norm[CHANNELS].copy()
    for col in CHANNELS:
        try:
            df_eeg[col] = pd.to_numeric(df_eeg[col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Channel '{col}' contains non-numeric values.") from exc

    values = df_eeg.to_numpy(dtype=float)
    if np.isnan(values).any() or np.isinf(values).any():
        raise ValueError("EEG input contains NaN or Inf values.")

    return df_eeg


def load_training_dataset(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the training CSV, map columns to EEG channel names, and compute binary target."""
    df = pd.read_csv(csv_path)
    expected_cols = CHANNELS + ["Class"]
    if len(df.columns) != len(expected_cols):
        raise ValueError(
            f"Expected {len(expected_cols)} columns in {csv_path}, got {len(df.columns)}."
        )
    df.columns = expected_cols
    df["target"] = df["Class"].astype(int) - 1
    df = df.drop(columns="Class")
    return df


def fit_signal_preprocessor(df_input: pd.DataFrame) -> tuple[pd.DataFrame, ICA]:
    """Fit ICA on raw EEG and return (cleaned_signal_df, fitted_ica)."""
    df_eeg = normalize_eeg_dataframe(df_input, min_rows=WINDOW_SIZE)
    df_centered = df_eeg - df_eeg.mean()
    raw = _to_mne_raw(df_centered)

    ica = ICA(n_components=ICA_N_COMPONENTS, random_state=RANDOM_STATE, max_iter="auto")
    ica.fit(raw.copy().filter(l_freq=1.0, h_freq=None))
    ica.exclude = list(ICA_EXCLUDE)

    clean = ica.apply(raw.copy()).get_data().T * 1e6
    clean = _highpass_filter(clean)
    return pd.DataFrame(clean, columns=CHANNELS), ica


def transform_signal(df_input: pd.DataFrame, ica: ICA) -> pd.DataFrame:
    """Apply a pre-fitted ICA artifact removal and 0.5 Hz high-pass filter to raw EEG."""
    df_eeg = normalize_eeg_dataframe(df_input, min_rows=WINDOW_SIZE)
    df_centered = df_eeg - df_eeg.mean()
    raw = _to_mne_raw(df_centered)

    clean = ica.apply(raw.copy()).get_data().T * 1e6
    clean = _highpass_filter(clean)
    return pd.DataFrame(clean, columns=CHANNELS)


def save_ica(ica: ICA, path: Path | str) -> Path:
    """Persist a fitted MNE ICA object to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ica.save(str(out_path), overwrite=True)
    return out_path


def load_ica(path: Path | str) -> ICA:
    """Load a persisted MNE ICA object from disk."""
    return mne.preprocessing.read_ica(str(path))
