"""
Preprocess Google ClusterData 2019 instance_usage traces.

Expected columns (trace v3 InstanceUsage):
  start_time, end_time, collection_id, instance_index, machine_id,
  alloc_collection_id, alloc_instance_index, collection_type,
  average_usage, maximum_usage, random_sample_usage,
  assigned_memory, page_cache_memory, cycles_per_instruction,
  memory_accesses_per_instruction, sample_rate,
  cpu_usage_distribution, tail_cpu_usage_distribution

Produces a regular 300-second demand series for CPU and memory,
which the prediction layer consumes as sliding windows.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WINDOW_US = 300_000_000  # Google sample windows are typically 300 seconds


def _parse_mapping(value: Any) -> dict:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, dict):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return {}
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(text)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError, json.JSONDecodeError):
            pass
    # Truncated CSV cells like "{'cpus': 0.008, 'memory': 0.009..."
    cpus = re.search(r"['\"]cpus['\"]\s*:\s*([0-9.eE+-]+)", text)
    memory = re.search(r"['\"]memory['\"]\s*:\s*([0-9.eE+-]+)", text)
    out = {}
    if cpus:
        out["cpus"] = float(cpus.group(1))
    if memory:
        out["memory"] = float(memory.group(1))
    return out


def _parse_list(value: Any) -> list[float]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(x) for x in value]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    if not text.endswith("]"):
        text = text.rstrip(",") + "]"
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(text)
            if isinstance(parsed, (list, tuple)):
                return [float(x) for x in parsed]
        except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
            pass
    return [float(x) for x in re.findall(r"[0-9.eE+-]+", text)]


def expand_usage_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    avg = out["average_usage"].map(_parse_mapping) if "average_usage" in out else None
    mx = out["maximum_usage"].map(_parse_mapping) if "maximum_usage" in out else None
    rnd = out["random_sample_usage"].map(_parse_mapping) if "random_sample_usage" in out else None

    if avg is not None:
        out["avg_cpu"] = avg.map(lambda d: d.get("cpus", np.nan)).astype(float)
        out["avg_memory"] = avg.map(lambda d: d.get("memory", np.nan)).astype(float)
    if mx is not None:
        out["max_cpu"] = mx.map(lambda d: d.get("cpus", np.nan)).astype(float)
        out["max_memory"] = mx.map(lambda d: d.get("memory", np.nan)).astype(float)
    if rnd is not None:
        out["sample_cpu"] = rnd.map(lambda d: d.get("cpus", np.nan)).astype(float)

    if "cpu_usage_distribution" in out:
        dist = out["cpu_usage_distribution"].map(_parse_list)
        out["cpu_p50"] = dist.map(lambda xs: xs[5] if len(xs) > 5 else np.nan)
        out["cpu_p90"] = dist.map(lambda xs: xs[9] if len(xs) > 9 else np.nan)
    if "tail_cpu_usage_distribution" in out:
        tail = out["tail_cpu_usage_distribution"].map(_parse_list)
        out["cpu_p99"] = tail.map(lambda xs: xs[-1] if xs else np.nan)

    return out


def _bucket_start(start_time: pd.Series) -> pd.Series:
    return (start_time.astype("int64") // WINDOW_US) * WINDOW_US


def aggregate_demand(
    df: pd.DataFrame,
    aggregation: str = "cluster",
    machine_id: int | None = None,
) -> pd.DataFrame:
    """
    Collapse per-instance rows into one demand observation per 300s window.

    cpu_demand / memory_demand are sums of average usage (normalized Google
    units). That matches the architecture's predicted demand Ĉ and M̂, which
    later feed the RL allocator.
    """
    work = df.copy()
    work["start_time"] = pd.to_numeric(work["start_time"], errors="coerce")
    work["end_time"] = pd.to_numeric(work["end_time"], errors="coerce")
    work = work.dropna(subset=["start_time"])
    work["time_bucket"] = _bucket_start(work["start_time"])

    if aggregation == "machine":
        if machine_id is None:
            machine_id = int(work["machine_id"].value_counts().idxmax())
        work = work[work["machine_id"] == machine_id]

    aggregations = {
        "cpu_demand": ("avg_cpu", "sum"),
        "memory_demand": ("avg_memory", "sum"),
        "cpu_util": ("avg_cpu", "mean"),
        "memory_util": ("avg_memory", "mean"),
        "n_instances": ("avg_cpu", "count"),
    }
    if "max_cpu" in work.columns:
        aggregations["max_cpu"] = ("max_cpu", "max")
    if "max_memory" in work.columns:
        aggregations["max_memory"] = ("max_memory", "max")
    if "assigned_memory" in work.columns:
        aggregations["assigned_memory"] = ("assigned_memory", "sum")
    if "page_cache_memory" in work.columns:
        aggregations["page_cache_memory"] = ("page_cache_memory", "sum")
    grouped = work.groupby("time_bucket", as_index=False).agg(**aggregations)
    grouped = grouped.sort_values("time_bucket").reset_index(drop=True)
    grouped["timestamp_sec"] = grouped["time_bucket"] / 1e6
    return grouped


def regularize_timeline(ts: pd.DataFrame, fill_method: str = "interpolate") -> pd.DataFrame:
    """Insert missing 300s slots so the LSTM sees a regular sequence."""
    if ts.empty:
        return ts
    start = int(ts["time_bucket"].min())
    end = int(ts["time_bucket"].max())
    full = pd.DataFrame({"time_bucket": np.arange(start, end + WINDOW_US, WINDOW_US)})
    merged = full.merge(ts, on="time_bucket", how="left")
    numeric = merged.select_dtypes(include=[np.number]).columns
    if fill_method == "interpolate":
        merged[numeric] = merged[numeric].interpolate(limit_direction="both")
    elif fill_method == "ffill":
        merged[numeric] = merged[numeric].ffill().bfill()
    else:
        merged[numeric] = merged[numeric].fillna(0.0)
    merged["timestamp_sec"] = merged["time_bucket"] / 1e6
    return merged


def clip_outliers(ts: pd.DataFrame, columns: list[str], z: float = 6.0) -> pd.DataFrame:
    out = ts.copy()
    for col in columns:
        if col not in out:
            continue
        values = out[col].astype(float)
        mu, sigma = values.mean(), values.std(ddof=0)
        if sigma == 0 or np.isnan(sigma):
            continue
        mask = (values - mu).abs() > z * sigma
        out.loc[mask, col] = np.nan
        out[col] = out[col].interpolate(limit_direction="both")
    return out


def apply_kalman(series: np.ndarray) -> np.ndarray:
    from pykalman import KalmanFilter

    data = np.asarray(series, dtype=float).reshape(-1, 1)
    data = np.nan_to_num(data, nan=np.nanmean(data) if np.isfinite(data).any() else 0.0)
    kf = KalmanFilter(initial_state_mean=float(data[0, 0]), n_dim_obs=1)
    filtered, _ = kf.filter(data)
    return filtered.ravel()


def load_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Put your Google instance_usage CSV/JSON there, or pass --raw-path."
        )
    if path.suffix.lower() in {".json", ".jsonl"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    return pd.read_csv(path)


def preprocess(
    raw_path: str | Path,
    processed_dir: str | Path,
    aggregation: str = "cluster",
    machine_id: int | None = None,
    fill_method: str = "interpolate",
    use_kalman: bool = True,
    clip: bool = True,
    outlier_z: float = 6.0,
) -> pd.DataFrame:
    raw = load_raw(raw_path)
    expanded = expand_usage_columns(raw)
    demand = aggregate_demand(expanded, aggregation=aggregation, machine_id=machine_id)
    demand = regularize_timeline(demand, fill_method=fill_method)

    feature_cols = ["cpu_demand", "memory_demand"]
    if clip:
        demand = clip_outliers(demand, feature_cols, z=outlier_z)

    if use_kalman and len(demand) >= 2:
        demand["cpu_demand"] = apply_kalman(demand["cpu_demand"].values)
        demand["memory_demand"] = apply_kalman(demand["memory_demand"].values)

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "demand_timeseries.csv"
    demand.to_csv(out_path, index=False)
    print(f"Wrote {len(demand)} regular 5-min samples to {out_path}")
    return demand


if __name__ == "__main__":
    import argparse
    from src.config import Config

    cfg = Config()
    parser = argparse.ArgumentParser(description="Preprocess Google cluster instance_usage traces")
    parser.add_argument("--raw-path", default=cfg.raw_path)
    parser.add_argument("--processed-dir", default=cfg.processed_dir)
    parser.add_argument("--aggregation", default=cfg.aggregation, choices=["cluster", "machine"])
    parser.add_argument("--machine-id", type=int, default=None)
    parser.add_argument("--no-kalman", action="store_true")
    args = parser.parse_args()
    preprocess(
        raw_path=args.raw_path,
        processed_dir=args.processed_dir,
        aggregation=args.aggregation,
        machine_id=args.machine_id,
        use_kalman=not args.no_kalman,
    )
