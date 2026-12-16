"""Training, Bayesian hyperparameter tuning, evaluation, and artifact persistence."""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CHANNELS,
    CLASS_LABELS,
    DATA_PATH,
    FS,
    ICA_FILENAME,
    LASSO_K,
    METADATA_FILENAME,
    MODEL_NAMES,
    MODEL_TITLES,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    SEARCH_SPACES,
    STEP_SIZE,
    TEST_DATA_PATH,
    WINDOW_SIZE,
)
from src.features import (
    create_labeled_windows,
    extract_window_features,
    select_lasso_features,
)
from src.preprocessing import fit_signal_preprocessor, load_training_dataset, save_ica

warnings.filterwarnings("ignore")


def block_split(
    windows: pd.DataFrame,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 70/30 block split with purging of overlapping train windows."""
    block_labels = windows.groupby("block")["target"].first()
    train_blocks, test_blocks = train_test_split(
        block_labels.index,
        test_size=0.3,
        stratify=block_labels,
        random_state=seed,
    )

    is_test = np.array(windows["block"].isin(test_blocks))
    is_train = np.array(windows["block"].isin(train_blocks))

    test_starts = windows["start"][is_test].to_numpy()
    test_ends = windows["end"][is_test].to_numpy()
    window_starts = windows["start"].to_numpy()
    window_ends = windows["end"].to_numpy()

    for i in np.where(is_train)[0]:
        overlap = (test_starts < window_ends[i]) & (test_ends > window_starts[i])
        if overlap.any():
            is_train[i] = False

    return is_train, is_test


def _make_l2_logreg(C: float) -> LogisticRegression:
    """Build L2 LogisticRegression compatible across scikit-learn versions."""
    try:
        return LogisticRegression(alpha=1.0 / C, max_iter=5000)
    except TypeError:
        return LogisticRegression(C=C, max_iter=5000)


def make_model(name: str, params: dict):
    """Instantiate one of the 6 classification pipelines/estimators."""
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            _make_l2_logreg(C=params["C"]),
        )
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(
                C=params["C"],
                gamma=params["gamma"],
                probability=True,
                random_state=RANDOM_STATE,
            ),
        )
    if name == "knn":
        return make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=params["n_neighbors"]),
        )
    if name == "tree":
        return DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=RANDOM_STATE,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            max_depth=params["max_depth"],
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model name: '{name}'. Expected one of {MODEL_NAMES}.")


def _to_params(space: dict, u: np.ndarray) -> dict:
    """Map unit-hypercube vector u into concrete typed hyperparameters."""
    params = {}
    for i, param in enumerate(space):
        low, high, kind = space[param]
        if kind == "log":
            params[param] = float(
                np.exp(np.log(low) + u[i] * (np.log(high) - np.log(low)))
            )
        else:
            params[param] = int(round(low + u[i] * (high - low)))
    return params


def bayes_search(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    cv: StratifiedGroupKFold,
    n_init: int = 5,
    n_iter: int = 20,
    seed: int = RANDOM_STATE,
) -> tuple[dict, float]:
    """Run Gaussian-process Bayesian optimization over SEARCH_SPACES[name]."""
    space = SEARCH_SPACES[name]
    rng = np.random.default_rng(seed)
    tried = []
    scores = []

    for i in range(n_init + n_iter):
        if i < n_init:
            u = rng.random(len(space))
        else:
            gp = GaussianProcessRegressor(
                kernel=Matern(nu=2.5),
                normalize_y=True,
                alpha=1e-4,
                random_state=seed,
            )
            gp.fit(np.array(tried), np.array(scores))
            candidates = rng.random((2000, len(space)))
            mean, std = gp.predict(candidates, return_std=True)
            z = (mean - max(scores)) / (std + 1e-9)
            expected_improvement = (mean - max(scores)) * norm.cdf(z) + std * norm.pdf(z)
            u = candidates[np.argmax(expected_improvement)]

        params = _to_params(space, u)
        score = float(
            cross_val_score(
                make_model(name, params),
                X_train,
                y_train,
                groups=groups_train,
                cv=cv,
                scoring="roc_auc",
            ).mean()
        )
        tried.append(u)
        scores.append(score)

    best_idx = int(np.argmax(scores))
    best_params = _to_params(space, tried[best_idx])
    best_cv_auc = float(scores[best_idx])
    return best_params, best_cv_auc


def evaluate_and_fit_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedGroupKFold,
) -> tuple[object, dict]:
    """Evaluate a model with 3-fold CV (Youden threshold), fit on train, and score test."""
    scores = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring="roc_auc",
        return_train_score=True,
    )

    validation_prob = cross_val_predict(
        model,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    fpr, tpr, cut = roc_curve(y_train, validation_prob)
    threshold = float(min(cut[np.argmax(tpr - fpr)], 1.0))

    model.fit(X_train, y_train)
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    validation_pred = (validation_prob >= threshold).astype(int)

    metrics = {
        "train_auc": float(scores["train_score"].mean()),
        "validation_auc": float(scores["test_score"].mean()),
        "validation_kappa": float(cohen_kappa_score(y_train, validation_pred)),
        "validation_balanced_accuracy": float(
            balanced_accuracy_score(y_train, validation_pred)
        ),
        "test_auc": float(roc_auc_score(y_test, test_prob)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_kappa": float(cohen_kappa_score(y_test, test_pred)),
        "test_f1": float(f1_score(y_test, test_pred)),
        "threshold": threshold,
    }
    return model, metrics


def save_test_split_csv(
    df_raw: pd.DataFrame,
    windows: pd.DataFrame,
    is_test: np.ndarray,
    output_path: Path | str = TEST_DATA_PATH,
) -> tuple[Path, int]:
    """Save the held-out raw EEG test rows (14 channels + ground-truth target)."""
    test_windows = windows[is_test]
    test_indices = sorted(
        {
            i
            for _, row in test_windows.iterrows()
            for i in range(int(row["start"]), int(row["end"]))
        }
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = CHANNELS + (["target"] if "target" in df_raw.columns else [])
    df_raw.iloc[test_indices][cols].to_csv(out_path, index=False)
    return out_path, len(test_indices)


def train_and_save_all(
    data_path: Path | str = DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
    k_features: int = LASSO_K,
    test_output_path: Path | str = TEST_DATA_PATH,
) -> dict:
    """Run preprocessing, Lasso feature selection, Bayesian tuning, and save all artifacts."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_training_dataset(data_path)
    clean_signal, ica = fit_signal_preprocessor(df_raw)
    windows = create_labeled_windows(df_raw)

    is_train, is_test = block_split(windows, seed=RANDOM_STATE)
    feature_table = extract_window_features(clean_signal, windows)
    y = windows["target"].astype(int)

    X_train_all = feature_table[is_train]
    y_train = y[is_train]
    groups_train = windows["block"][is_train]

    selected_features, selection_freq = select_lasso_features(
        X_train_all,
        y_train,
        groups_train,
        k=k_features,
    )

    X = feature_table[selected_features]
    X_train = X[is_train]
    X_test = X[is_test]
    y_test = y[is_test]

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    models_meta = {}
    for name in MODEL_NAMES:
        best_params, _cv_auc = bayes_search(
            name=name,
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            cv=cv,
        )
        estimator = make_model(name, best_params)
        fitted_model, metrics = evaluate_and_fit_model(
            model=estimator,
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            X_test=X_test,
            y_test=y_test,
            cv=cv,
        )

        model_filename = f"{name}.joblib"
        joblib.dump(fitted_model, out_dir / model_filename)

        models_meta[name] = {
            "title": MODEL_TITLES[name],
            "model_file": model_filename,
            "best_params": best_params,
            "threshold": metrics["threshold"],
            "metrics": {
                k: v for k, v in metrics.items() if k != "threshold"
            },
        }
        print(
            f"[{name}] val_auc={metrics['validation_auc']:.3f} "
            f"test_auc={metrics['test_auc']:.3f} "
            f"threshold={metrics['threshold']:.3f} "
            f"params={best_params}"
        )

    best_model_name = max(
        MODEL_NAMES,
        key=lambda m: models_meta[m]["metrics"]["validation_auc"],
    )

    save_ica(ica, out_dir / ICA_FILENAME)
    test_csv_path, test_raw_rows = save_test_split_csv(
        df_raw=df_raw,
        windows=windows,
        is_test=is_test,
        output_path=test_output_path,
    )
    try:
        test_data_file = str(test_csv_path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        test_data_file = str(test_csv_path)

    metadata = {
        "feature_set": f"lasso_{k_features}",
        "selected_features": selected_features,
        "lasso_selection_frequencies": {
            feat: selection_freq[feat] for feat in selected_features
        },
        "channels": CHANNELS,
        "sampling_rate_hz": FS,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "best_model": best_model_name,
        "ica_file": ICA_FILENAME,
        "test_data_file": test_data_file,
        "split_summary": {
            "total_windows": int(len(windows)),
            "total_blocks": int(windows["block"].nunique()),
            "train_windows": int(is_train.sum()),
            "test_windows": int(is_test.sum()),
            "purged_windows": int((~is_train & ~is_test).sum()),
            "test_raw_rows": int(test_raw_rows),
        },
        "models": models_meta,
    }

    with open(out_dir / METADATA_FILENAME, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved 6 models + ICA + metadata to {out_dir}")
    print(f"Saved held-out test CSV ({test_raw_rows} rows) to {test_csv_path}")
    print(f"Best model by validation AUC: {best_model_name}")
    return metadata


if __name__ == "__main__":
    train_and_save_all()
