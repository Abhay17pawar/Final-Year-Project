"""Run a trained predictor to emit next-step Ĉ (CPU) and M̂ (memory)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from src.config import Config


def load_latest_series(processed_csv: Path, features: list[str], window_size: int) -> np.ndarray:
    ts = pd.read_csv(processed_csv)
    if len(ts) < window_size:
        raise ValueError(f"Need at least {window_size} processed rows, got {len(ts)}")
    return ts[features].astype(float).values[-window_size:]


def predict_next(
    model_path: str | Path,
    processed_csv: str | Path,
    scaler_x_path: str | Path,
    scaler_y_path: str | Path,
    features: list[str],
    targets: list[str],
    window_size: int,
) -> dict[str, float]:
    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    model = load_model(model_path)
    window = load_latest_series(Path(processed_csv), features, window_size)
    x = scaler_x.transform(window).astype(np.float32)[np.newaxis, ...]
    y_s = model.predict(x, verbose=0)
    y = scaler_y.inverse_transform(y_s)[0]
    return {name: float(val) for name, val in zip(targets, y)}


def main() -> None:
    cfg = Config()
    p = argparse.ArgumentParser(description="Predict next CPU/memory demand")
    p.add_argument("--model-path", default=str(Path(cfg.model_dir) / "lstm.keras"))
    p.add_argument("--processed-csv", default=str(Path(cfg.processed_dir) / "demand_timeseries.csv"))
    args = p.parse_args()

    pred = predict_next(
        model_path=args.model_path,
        processed_csv=args.processed_csv,
        scaler_x_path=Path(cfg.model_dir) / "scaler_x.pkl",
        scaler_y_path=Path(cfg.model_dir) / "scaler_y.pkl",
        features=cfg.features,
        targets=cfg.targets,
        window_size=cfg.window_size,
    )
    print("Predicted next-window demand:")
    print(f"  CPU    C_hat = {pred['cpu_demand']:.6f}")
    print(f"  Memory M_hat = {pred['memory_demand']:.6f}")


if __name__ == "__main__":
    main()
