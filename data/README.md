# Data

The raw sources total ~11 GB and are not stored in git. Three ways to get the data:

## 1. Compact extracts for the final pipeline / Colab (120 MB, recommended)

The raw tables, already filtered to the project scope (2018-2021, flights departing the 18 scoped airports) but **not cleaned**. Each file is zstd Parquet, attached to the GitHub release [`data-v1`](https://github.com/ShadiiAM/COMP333-Flight-Delays/releases/tag/data-v1). The Colab notebook downloads them automatically.

| File | Rows | Content |
|---|---:|---|
| `flights.parquet` | 6,246,813 | BTS flights: pre-departure columns (allowlist), target `ArrDel15`, and 5 columns used only by cleaning rules |
| `ghcn_daily.parquet` | 1,842,870 | NOAA GHCN-Daily airport stations (`USW…`), values as stored (tenths of °C / mm) |
| `meteostat_daily.parquet` | 71,588 | Meteostat daily weather, US stations |
| `meteostat_cities.parquet` | 49 | Meteostat station → city, state, coordinates |
| `airports.parquet` | 9,052 | OurAirports rows with an IATA code |
| `airline_names.parquet` | 12 | Airline code → name (from Kaggle "Flight Delay and Causes") |
| `eval_ids.parquet` | 1,456,511 | The fixed validation (Jan-Jun 2021) and test (Jul-Dec 2021) flights and their labels |

Rebuild them yourself with `uv run python scripts/export_colab_data.py` (needs option 2 first).

## 2. Full raw data (≈11 GB) and the DuckDB database

```bash
bash scripts/download_data.sh             # -> data/raw/  (needs a Kaggle API token)
uv run python scripts/build_db.py         # -> data/processed/flights.duckdb, runs 16 checks
```

Sources:
- [BTS TranStats On-Time Performance, Marketing Carrier](https://www.transtats.bts.gov) (48 monthly files)
- Kaggle: [`arvindnagaonkar/flight-delay`](https://www.kaggle.com/datasets/arvindnagaonkar/flight-delay), [`guillemservera/global-daily-climate-data`](https://www.kaggle.com/datasets/guillemservera/global-daily-climate-data), [`nachiketkamod/weather-dataset-us`](https://www.kaggle.com/datasets/nachiketkamod/weather-dataset-us) and [`undersc0re/flight-delay-and-causes`](https://www.kaggle.com/datasets/undersc0re/flight-delay-and-causes)
- [OurAirports](https://ourairports.com/data/)

## 3. Files committed here: `data/llm/`

The samples used for the direct-LLM-prediction comparison (`scripts/make_llm_samples.py`):
- `train_examples.csv`: 300 labelled 2018-2019 flights, shown to the LLMs inline.
- `train_large.csv`: 20,000 flights, for the code-allowed run.
- `test_features.csv`: 2,000 test flights without labels.
- `test_labels.csv`: the labels, used only for scoring.
- `llm_predictions.csv`: every LLM run's 0/1 predictions.
