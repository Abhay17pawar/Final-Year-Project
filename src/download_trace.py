"""Download a small slice of Google ClusterData 2019 instance_usage (public GCS)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from src.config import ROOT

DEFAULT_URL = (
    "https://storage.googleapis.com/clusterdata_2019_a/instance_usage-000000000000.json.gz"
)
WINDOW_US = 300_000_000
NESTED_FIELDS = (
    "average_usage",
    "maximum_usage",
    "random_sample_usage",
    "cpu_usage_distribution",
    "tail_cpu_usage_distribution",
)
COLUMNS = [
    "start_time",
    "end_time",
    "collection_id",
    "instance_index",
    "machine_id",
    "alloc_collection_id",
    "alloc_instance_index",
    "collection_type",
    "average_usage",
    "maximum_usage",
    "random_sample_usage",
    "assigned_memory",
    "page_cache_memory",
    "cycles_per_instruction",
    "memory_accesses_per_instruction",
    "sample_rate",
    "cpu_usage_distribution",
    "tail_cpu_usage_distribution",
]


def _iter_json_lines(url: str) -> Iterator[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "cloud-workload-prediction"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        with gzip.GzipFile(fileobj=resp) as gz:
            for raw in gz:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                yield json.loads(line)


def _stringify(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return value


def download_rows(
    url: str,
    n_rows: int,
    per_window: int,
) -> list[dict[str, Any]]:
    """
    Stream the public gzip JSON shard and keep at most `per_window` rows per
    300s bucket so 20k rows cover many timesteps (a raw prefix is usually one window).
    """
    kept: list[dict[str, Any]] = []
    per_bucket: dict[int, int] = defaultdict(int)
    scanned = 0
    for obj in _iter_json_lines(url):
        scanned += 1
        try:
            start = int(obj.get("start_time", 0))
        except (TypeError, ValueError):
            continue
        bucket = (start // WINDOW_US) * WINDOW_US
        if per_bucket[bucket] >= per_window:
            continue
        if "average_usage" not in obj:
            continue
        kept.append(obj)
        per_bucket[bucket] += 1
        if len(kept) >= n_rows:
            break
        if scanned % 50_000 == 0:
            print(f"scanned {scanned} lines, kept {len(kept)} rows, windows={len(per_bucket)}")
    print(f"Finished scan={scanned} kept={len(kept)} unique_windows={len(per_bucket)}")
    if len(kept) < n_rows:
        raise RuntimeError(f"Only collected {len(kept)} rows (wanted {n_rows}). Try a larger shard or lower --per-window.")
    return kept


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _stringify(row.get(k)) for k in COLUMNS})
    print(f"Wrote {len(rows)} rows to {path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Download Google ClusterData 2019 instance_usage rows")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--n-rows", type=int, default=80_000)
    p.add_argument("--per-window", type=int, default=40, help="Max instance rows kept per 5-min bucket")
    p.add_argument(
        "--out",
        default=str(ROOT / "data" / "raw" / "google_instance_usage_80k.csv"),
    )
    args = p.parse_args()
    rows = download_rows(args.url, args.n_rows, args.per_window)
    write_csv(rows, Path(args.out))


if __name__ == "__main__":
    main()
