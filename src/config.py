"""Default hyperparameters for the Google cluster prediction layer."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    # Paths
    raw_path: str = str(ROOT / "data" / "sample" / "google_instance_usage_sample.csv")
    processed_dir: str = str(ROOT / "data" / "processed")
    model_dir: str = str(ROOT / "models" / "saved")
    results_dir: str = str(ROOT / "results")

    # Aggregation
    # cluster: sum demand across all instances in each 300s window
    # machine: one series per machine_id (picks the busiest machine by default)
    aggregation: str = "cluster"
    machine_id: int | None = None

    # Time series
    window_size: int = 12  # 12 * 5 min = 1 hour lookback
    horizon: int = 1  # predict next 5-minute window
    features: List[str] = field(default_factory=lambda: ["cpu_demand", "memory_demand"])
    targets: List[str] = field(default_factory=lambda: ["cpu_demand", "memory_demand"])

    # Cleaning
    fill_method: str = "interpolate"  # interpolate | ffill | zero
    use_kalman: bool = True
    clip_outliers: bool = True
    outlier_z: float = 6.0

    # Split (time-ordered, no shuffle)
    train_ratio: float = 0.7
    val_ratio: float = 0.15

    # Model
    model_name: str = "lstm"  # lstm | bilstm | gru
    use_attention: bool = False
    units: int = 64
    dropout: float = 0.2
    cnn_filters: int = 64
    cnn_kernel: int = 3

    # Training
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    patience: int = 8
    seed: int = 42
