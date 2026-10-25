"""Sliding-window dataset construction for the prediction layer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


@dataclass
class WindowedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler_x: MinMaxScaler
    scaler_y: MinMaxScaler
    feature_names: list[str]
    target_names: list[str]


def create_windows(
    values: np.ndarray,
    targets: np.ndarray,
    window_size: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    last = len(values) - window_size - horizon + 1
    for i in range(last):
        xs.append(values[i : i + window_size])
        ys.append(targets[i + window_size : i + window_size + horizon])
    X = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32)
    if horizon == 1:
        y = y.reshape(len(y), -1)
    else:
        y = y.reshape(len(y), horizon * targets.shape[1])
    return X, y


def split_time_ordered(X: np.ndarray, y: np.ndarray, train_ratio: float, val_ratio: float):
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]
    return X_train, y_train, X_val, y_val, X_test, y_test


def build_dataset(
    ts: pd.DataFrame,
    features: list[str],
    targets: list[str],
    window_size: int,
    horizon: int,
    train_ratio: float,
    val_ratio: float,
    scaler_dir: str | Path | None = None,
) -> WindowedData:
    missing = [c for c in features + targets if c not in ts.columns]
    if missing:
        raise KeyError(f"Missing columns after preprocessing: {missing}")

    x_raw = ts[features].astype(float).values
    y_raw = ts[targets].astype(float).values

    scaler_x = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    x_scaled = scaler_x.fit_transform(x_raw)
    y_scaled = scaler_y.fit_transform(y_raw)

    X, y = create_windows(x_scaled, y_scaled, window_size, horizon)
    if len(X) < 10:
        raise ValueError(
            f"Only {len(X)} windows from {len(ts)} rows. "
            "Need a longer trace, or reduce --window-size."
        )

    X_train, y_train, X_val, y_val, X_test, y_test = split_time_ordered(
        X, y, train_ratio, val_ratio
    )

    if scaler_dir is not None:
        scaler_dir = Path(scaler_dir)
        scaler_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler_x, scaler_dir / "scaler_x.pkl")
        joblib.dump(scaler_y, scaler_dir / "scaler_y.pkl")

    return WindowedData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler_x=scaler_x,
        scaler_y=scaler_y,
        feature_names=features,
        target_names=targets,
    )
