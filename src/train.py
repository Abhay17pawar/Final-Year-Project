"""Train LSTM, BiLSTM, or GRU on preprocessed Google cluster demand."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.config import Config
from src.dataset import WindowedData, build_dataset
from src.models import build_model, compile_model
from src.preprocess import preprocess


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def metrics_report(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    report = {}
    for i, name in enumerate(names):
        yt, yp = y_true[:, i], y_pred[:, i]
        report[name] = {
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "mae": float(mean_absolute_error(yt, yp)),
            "r2": float(r2_score(yt, yp)),
        }
    report["overall_rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return report


def plot_history(history, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def plot_forecast(y_true, y_pred, names, path: Path) -> None:
    n = y_true.shape[1]
    fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n), sharex=True)
    if n == 1:
        axes = [axes]
    elapsed_days = np.arange(len(y_true)) * 5 / (60 * 24)
    for i, ax in enumerate(axes):
        ax.plot(elapsed_days, y_true[:, i], label="actual")
        ax.plot(elapsed_days, y_pred[:, i], label="predicted", alpha=0.85)
        ax.set_ylabel(names[i])
        ax.legend()
    axes[-1].set_xlabel("Elapsed test time (days; one step = 5 minutes)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_model_comparison(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    names: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 4 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]
    elapsed_days = np.arange(len(y_true)) * 5 / (60 * 24)
    for i, ax in enumerate(axes):
        ax.plot(elapsed_days, y_true[:, i], label="actual", color="black", linewidth=1.5)
        for model_name, y_pred in predictions.items():
            ax.plot(elapsed_days, y_pred[:, i], label=model_name.upper(), alpha=0.8)
        ax.set_ylabel(names[i])
        ax.legend()
    axes[-1].set_xlabel("Elapsed test time (days; one step = 5 minutes)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_one(
    cfg: Config,
    data: WindowedData,
    model_name: str,
    predictions: dict[str, np.ndarray],
) -> dict:
    set_seed(cfg.seed)
    output_dim = data.y_train.shape[1]
    model = build_model(
        name=model_name,
        input_shape=(cfg.window_size, len(cfg.features)),
        output_dim=output_dim,
        units=cfg.units,
        dropout=cfg.dropout,
        use_attention=cfg.use_attention,
        cnn_filters=cfg.cnn_filters,
        cnn_kernel=cfg.cnn_kernel,
    )
    compile_model(model, learning_rate=cfg.learning_rate)
    model.summary()

    tag = f"{model_name}{'_attn' if cfg.use_attention else ''}"
    model_dir = Path(cfg.model_dir)
    results_dir = Path(cfg.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt = model_dir / f"{tag}.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, cfg.patience // 2)),
        ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        data.X_train,
        data.y_train,
        validation_data=(data.X_val, data.y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        verbose=1,
        callbacks=callbacks,
        shuffle=False,
    )

    y_pred_s = model.predict(data.X_test, verbose=0)
    y_true = data.scaler_y.inverse_transform(data.y_test)
    y_pred = data.scaler_y.inverse_transform(y_pred_s)
    predictions[model_name] = y_pred

    report = metrics_report(y_true, y_pred, data.target_names)
    report["model"] = tag
    print(json.dumps(report, indent=2))

    plot_history(history, results_dir / f"{tag}_loss.png")
    plot_forecast(y_true, y_pred, data.target_names, results_dir / f"{tag}_forecast.png")
    (results_dir / f"{tag}_metrics.json").write_text(json.dumps(report, indent=2))
    model.save(ckpt)
    return report


def parse_args() -> argparse.Namespace:
    cfg = Config()
    p = argparse.ArgumentParser(description="Train the prediction layer")
    p.add_argument("--raw-path", default=cfg.raw_path)
    p.add_argument("--model", default="all", choices=["lstm", "bilstm", "gru", "all"])
    p.add_argument("--attention", action="store_true", help="CNN + attention (reference repo)")
    p.add_argument("--window-size", type=int, default=cfg.window_size)
    p.add_argument("--horizon", type=int, default=cfg.horizon)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--units", type=int, default=cfg.units)
    p.add_argument("--aggregation", default=cfg.aggregation, choices=["cluster", "machine"])
    p.add_argument("--machine-id", type=int, default=None)
    p.add_argument("--no-kalman", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    cfg.raw_path = args.raw_path
    cfg.window_size = args.window_size
    cfg.horizon = args.horizon
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.units = args.units
    cfg.aggregation = args.aggregation
    cfg.machine_id = args.machine_id
    cfg.use_kalman = not args.no_kalman
    cfg.use_attention = args.attention

    ts = preprocess(
        raw_path=cfg.raw_path,
        processed_dir=cfg.processed_dir,
        aggregation=cfg.aggregation,
        machine_id=cfg.machine_id,
        use_kalman=cfg.use_kalman,
    )
    data = build_dataset(
        ts,
        features=cfg.features,
        targets=cfg.targets,
        window_size=cfg.window_size,
        horizon=cfg.horizon,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        scaler_dir=cfg.model_dir,
    )
    print(
        f"windows: train={len(data.X_train)} val={len(data.X_val)} test={len(data.X_test)} "
        f"X={data.X_train.shape} y={data.y_train.shape}"
    )

    names = ["lstm", "bilstm", "gru"] if args.model == "all" else [args.model]
    predictions: dict[str, np.ndarray] = {}
    reports = [train_one(cfg, data, name, predictions) for name in names]
    if len(names) > 1:
        y_true = data.scaler_y.inverse_transform(data.y_test)
        plot_model_comparison(
            y_true,
            predictions,
            data.target_names,
            Path(cfg.results_dir) / "model_comparison_forecast.png",
        )
    (Path(cfg.results_dir) / "comparison.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
