"""Write a small Google-style instance_usage CSV so the pipeline can run without BigQuery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT

WINDOW_US = 300_000_000


def generate(n_windows: int = 7 * 288, n_instances: int = 8, seed: int = 42) -> pd.DataFrame:
    """One simulated week of 5-minute samples for a handful of tasks."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = 900_000_000_000
    for w in range(n_windows):
        start = t0 + w * WINDOW_US
        end = start + WINDOW_US
        diurnal = 0.5 + 0.4 * np.sin(2 * np.pi * w / 288)
        burst = 0.25 if 40 <= (w % 72) <= 48 else 0.0
        for inst in range(n_instances):
            cpu = np.clip(0.02 + 0.08 * diurnal + burst + 0.015 * rng.normal(), 0.0001, 0.95)
            mem = np.clip(0.03 + 0.05 * diurnal + 0.4 * burst + 0.01 * rng.normal(), 0.0001, 0.95)
            mx_cpu = np.clip(cpu * (1.6 + 0.4 * rng.random()), 0, 1)
            mx_mem = np.clip(mem * (1.2 + 0.2 * rng.random()), 0, 1)
            dist = np.clip(np.linspace(cpu * 0.2, mx_cpu, 10) + 0.002 * rng.normal(size=10), 0, 1)
            tail = np.clip(np.linspace(mx_cpu * 0.85, mx_cpu, 9) + 0.001 * rng.normal(size=9), 0, 1)
            rows.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "collection_id": 330587238433,
                    "instance_index": inst,
                    "machine_id": 23624491139 + inst % 3,
                    "alloc_collection_id": 330587160469,
                    "alloc_instance_index": inst,
                    "collection_type": 0,
                    "average_usage": {"cpus": float(cpu), "memory": float(mem)},
                    "maximum_usage": {"cpus": float(mx_cpu), "memory": float(mx_mem)},
                    "random_sample_usage": {"cpus": float(np.clip(cpu + 0.01 * rng.normal(), 0, 1))},
                    "assigned_memory": float(0.05 + 0.02 * rng.random()),
                    "page_cache_memory": float(0.002 + 0.001 * rng.random()),
                    "cycles_per_instruction": float(0.9 + 0.2 * rng.random()),
                    "memory_accesses_per_instruction": float(0.0015 + 0.001 * rng.random()),
                    "sample_rate": 1.0,
                    "cpu_usage_distribution": dist.tolist(),
                    "tail_cpu_usage_distribution": tail.tolist(),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    out = ROOT / "data" / "sample" / "google_instance_usage_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
