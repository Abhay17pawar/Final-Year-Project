# Cloud Prediction

Forecast short-term CPU and memory demand from Google ClusterData 2019 `instance_usage` traces. The project converts per-instance measurements into a regular five-minute demand series, trains recurrent neural-network models, evaluates them on later time windows, and plots their forecasts.

## At a glance

- **Inputs:** Google Borg `instance_usage` CSV or JSON/JSONL data.
- **Prediction targets:** aggregated CPU and memory demand.
- **Time resolution:** five-minute windows.
- **Default forecast:** next five-minute window from the previous 12 windows (one hour of history).
- **Models:** LSTM, bidirectional LSTM (BiLSTM), and GRU; optional CNN + attention.
- **Evaluation:** chronological 70% training / 15% validation / 15% test split.
- **Ways to run:** Python or Docker.

## How the pipeline works

```text
Google instance_usage rows
          |
          v
Parse CPU/memory fields and aggregate instances into 5-minute buckets
          |
          v
Fill missing buckets, clip outliers, optionally apply Kalman filtering
          |
          v
Build sliding windows, scale values, and split chronologically
          |
          v
Train LSTM / BiLSTM / GRU and evaluate next-window CPU + memory forecasts
          |
          v
Save models, metrics, loss plots, forecast plots, and model comparison
```

In cluster mode, demand is the **sum** of instance CPU and memory usage within each time bucket. In machine mode, the series is for one host. The default lookback is 12 five-minute samples, and the default horizon is one five-minute sample.

## Repository layout

```text
.
├── data/
│   ├── sample/       # Small synthetic dataset, included in the repository
│   ├── raw/          # Downloaded traces (ignored by Git)
│   └── processed/    # Aggregated time series (ignored by Git)
├── models/
│   ├── checkpoints/  # Training checkpoints (ignored by Git)
│   └── saved/        # Trained models and scalers (ignored by Git)
├── results/          # Generated plots and metrics (ignored by Git)
├── src/
│   ├── download_trace.py
│   ├── generate_sample.py
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
├── Dockerfile
├── .dockerignore
├── .gitignore
└── requirements.txt
```

## Requirements

### Python

- Python 3.10–3.12 (Python 3.11 is recommended; the Docker image uses it).
- `pip`.
- Several gigabytes of available memory are recommended for TensorFlow and training.

### Docker (optional)

- Docker Desktop or another Docker Engine.
- On Windows, start Docker Desktop and use its Linux-container engine before building.

TensorFlow may use the CPU if a compatible GPU-enabled TensorFlow setup is not available. Docker is configured as a portable CPU image; GPU passthrough is not configured.

## Install and run with Python

The commands below are for **Windows PowerShell**, from the repository root.

### 1. Create an environment and install dependencies

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, either adjust the execution policy for your user or call the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Choose a dataset

#### Quick start: synthetic sample

A seven-day synthetic sample is included at `data/sample/google_instance_usage_sample.csv`. To regenerate it:

```powershell
python -m src.generate_sample
```

This creates 16,128 raw instance rows, which aggregate into 2,016 five-minute windows. It is useful for checking that the pipeline runs; it is **not real production workload data**.

#### Download a Google ClusterData trace

The downloader reads the public Google ClusterData 2019 shard and keeps up to 40 instance rows per five-minute bucket until it has collected 80,000 rows:

```powershell
python -m src.download_trace
```

By default this writes `data/raw/google_instance_usage_80k.csv`. Downloaded data is ignored by Git. You can change the requested count and output path:

```powershell
python -m src.download_trace --n-rows 40000 --out data/raw/google_instance_usage_40k.csv
```

For a different input file, pass its path to `--raw-path` when training.

### 3. Train and evaluate the models

Train all three models on the downloaded trace:

```powershell
python -m src.train `
  --raw-path data/raw/google_instance_usage_80k.csv `
  --model all `
  --epochs 50
```

Or run the pipeline against the included synthetic sample:

```powershell
python -m src.train --model all --epochs 50
```

Train only one model:

```powershell
python -m src.train --raw-path data/raw/google_instance_usage_80k.csv --model gru --epochs 50
```

The script prints the number of training, validation, and test windows. It writes the processed time series, fitted scalers, model files, metrics, and plots to the directories described below. Training replaces generated files with the same names; copy any previous results you want to preserve.

### 4. Run a next-window prediction

After training, the processed series, model, and scalers are available locally. For example, use the trained GRU:

```powershell
python -m src.predict --model-path models/saved/gru.keras
```

Use `models/saved/lstm.keras` or `models/saved/bilstm.keras` to select another trained model. The prediction script uses the latest 12 rows of `data/processed/demand_timeseries.csv` and prints CPU and memory demand estimates for the next five-minute window.

## Docker

Docker builds a CPU-oriented image containing the code, dependencies, and bundled synthetic sample. Run these commands from the repository root in PowerShell.

### Build the image

```powershell
docker build -t cloud-workload-prediction .
```

### Train on the bundled sample

Mount output directories so results are kept on the host after the container exits:

```powershell
docker run --rm `
  --mount "type=bind,source=$($PWD.Path)\results,target=/app/results" `
  --mount "type=bind,source=$($PWD.Path)\models\saved,target=/app/models/saved" `
  --mount "type=bind,source=$($PWD.Path)\data\processed,target=/app/data/processed" `
  cloud-workload-prediction
```

The image's default command trains all three models using the bundled synthetic sample. To train on a downloaded trace, mount the raw-data directory read-only and override the default command:

```powershell
docker run --rm `
  --mount "type=bind,source=$($PWD.Path)\data\raw,target=/app/data/raw,readonly" `
  --mount "type=bind,source=$($PWD.Path)\results,target=/app/results" `
  --mount "type=bind,source=$($PWD.Path)\models\saved,target=/app/models/saved" `
  --mount "type=bind,source=$($PWD.Path)\data\processed,target=/app/data/processed" `
  cloud-workload-prediction `
  python -m src.train --raw-path data/raw/google_instance_usage_80k.csv --model all --epochs 50
```

Docker does not include the downloaded trace or previously trained models in the image. Mount or copy those files explicitly when needed.

## Command-line options

`python -m src.train --help` lists the current options. The most useful are:

| Option | Default | Description |
| --- | --- | --- |
| `--raw-path PATH` | Bundled synthetic sample | Input instance-usage CSV/JSON/JSONL. |
| `--model NAME` | `all` | Train `lstm`, `bilstm`, `gru`, or `all`. |
| `--epochs N` | `50` | Maximum training epochs; early stopping may finish sooner. |
| `--batch-size N` | `32` | Training batch size. |
| `--window-size N` | `12` | Number of past five-minute samples per input window. |
| `--aggregation MODE` | `cluster` | `cluster` sums instance usage; `machine` selects one machine. |
| `--machine-id ID` | Busiest machine | Machine to use when `--aggregation machine` is selected. |
| `--attention` | Off | Use the optional CNN + attention model variant. |
| `--no-kalman` | Off | Disable Kalman filtering. |

The current evaluation and reporting pipeline is designed for one-step-ahead forecasting (`--horizon 1`): predict the next five-minute window.

## Generated outputs

| Location | Contents |
| --- | --- |
| `data/processed/demand_timeseries.csv` | Regularized five-minute demand series used by training and prediction. |
| `models/saved/*.keras` | Trained Keras models. |
| `models/saved/scaler_x.pkl`, `models/saved/scaler_y.pkl` | Feature and target scalers needed for prediction. |
| `results/*_metrics.json` | Per-model CPU/memory RMSE, MAE, R², and overall RMSE. |
| `results/comparison.json` | Metrics for the models trained in the latest `--model all` run. |
| `results/*_loss.png` | Training and validation loss by epoch. |
| `results/*_forecast.png` | Actual versus predicted demand for each model. |
| `results/model_comparison_forecast.png` | Actual series compared with all trained models. |

Forecast plot x-axes show elapsed time in the test set. Each point represents one five-minute window.

## Understanding evaluation and limitations

- The split is time ordered: the earliest windows train the model, the following windows tune it, and the final windows are used for test metrics.
- **RMSE** and **MAE** measure forecast error in the demand units; lower is better. **R²** measures variance explained; closer to 1 is better. R² is not a percentage-accuracy score.
- The downloaded trace is a capped sample (at most 40 rows per bucket), not a complete cluster trace. The downloader and aggregation settings affect what “cluster demand” means.
- Missing five-minute buckets are interpolated. Long gaps may therefore create synthetic values that can make a forecast easier than forecasting from fully observed data.
- Current outlier clipping, Kalman filtering, and MinMax scaling are applied before the chronological split, so they can use information from the later test period. Treat metrics as exploratory rather than a fully independent benchmark.
- For stronger validation, compare against a persistence baseline (predict the next value as the latest observed value), fit preprocessing/scalers only on training data, and test on a separate time period or workload.
- Results from the synthetic sample are for pipeline smoke-testing only; they should not be presented as real-world performance.

## Git and large files

The `.gitignore` excludes downloaded raw data, processed data, model checkpoints, saved models, scalers, generated plots/metrics, virtual environments, and local caches. The bundled sample, source code, dependency manifest, Docker files, and documentation remain available for GitHub.

Before pushing, check what Git will include:

```powershell
git status --short
git check-ignore -v data/raw/google_instance_usage_80k.csv models/saved/gru.keras results/comparison.json
```

Do not commit private workload traces, credentials, or other sensitive data.

## Troubleshooting

**`ModuleNotFoundError` while running a command**

Activate the virtual environment and install dependencies with `pip install -r requirements.txt`.

**Docker cannot connect to its engine**

Start Docker Desktop, wait until the engine is ready, then retry `docker build`.

**Input CSV is rejected or outputs are empty**

Check that the file has `start_time` and `average_usage` columns, with `average_usage` containing CPU and memory values. See the example in the Data section.

**Training ends before the requested epoch count**

This is expected when validation loss stops improving: early stopping is enabled to restore the best validation weights.

## License and data provenance

The downloader retrieves a public Google ClusterData 2019 `instance_usage` shard. Follow the dataset provider's terms and citation requirements when using or redistributing trace data. No downloaded real traces, trained models, or generated result artifacts are required to use or clone this repository.
