#!/usr/bin/env bash
# Download the project's Kaggle datasets into data/raw/<name>/ and unzip them.
# Auth: Kaggle API token in ~/.kaggle/access_token (Bearer token).
# Usage: bash scripts/download_data.sh [name ...]   (no args = all datasets)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
TOKEN="$(cat "$HOME/.kaggle/access_token")"

ref_for() {
  case "$1" in
    flight_delay)         echo "arvindnagaonkar/flight-delay" ;;
    global_daily_climate) echo "guillemservera/global-daily-climate-data" ;;
    flight_delay_causes)  echo "undersc0re/flight-delay-and-causes" ;;
    weather_us)           echo "nachiketkamod/weather-dataset-us" ;;
    *) echo "unknown dataset: $1" >&2; exit 1 ;;
  esac
}

if [ $# -eq 0 ]; then
  set -- flight_delay_causes global_daily_climate flight_delay weather_us ourairports bts_ontime
fi

for name in "$@"; do
  dir="$RAW/$name"
  mkdir -p "$dir"
  if [ -f "$dir/.done" ]; then echo "[$name] already downloaded, skipping"; continue; fi

  # BTS TranStats (official, not on Kaggle): Marketing Carrier On-Time Performance,
  # one zip per month 2018-01 .. 2021-12. Each month's CSV (~300 MB) is converted
  # to a zstd Parquet file with DuckDB and the CSV deleted. Resumable per month.
  if [ "$name" = "bts_ontime" ]; then
    for year in 2018 2019 2020 2021; do
      for month in 1 2 3 4 5 6 7 8 9 10 11 12; do
        out="$dir/bts_${year}_$(printf %02d "$month").parquet"
        [ -f "$out" ] && continue
        echo "[$name] $year-$month ..."
        tmp="$dir/tmp_${year}_${month}"
        rm -rf "$tmp" "$out.part"   # leftovers from an interrupted run
        mkdir -p "$tmp"
        curl -fL --retry 3 -o "$tmp/m.zip" \
          "https://transtats.bts.gov/PREZIP/On_Time_Marketing_Carrier_On_Time_Performance_Beginning_January_2018_${year}_${month}.zip"
        unzip -o -q "$tmp/m.zip" -d "$tmp"
        csv="$(ls "$tmp"/*.csv)"
        # Write to a .part file and rename when complete, so an interrupted run never
        # leaves a truncated parquet that the resume check above would skip.
        "$ROOT/.venv/bin/python" -I "$ROOT/scripts/bts_csv_to_parquet.py" "$csv" "$out.part"
        mv "$out.part" "$out"
        rm -rf "$tmp"
      done
    done
    touch "$dir/.done"
    echo "[$name] done: $(du -sh "$dir" | cut -f1)"
    continue
  fi

  # OurAirports (open data, not on Kaggle): airport coordinates + IATA codes.
  if [ "$name" = "ourairports" ]; then
    echo "[$name] downloading airports.csv ..."
    curl -fL --retry 3 -o "$dir/airports.csv" "https://davidmegginson.github.io/ourairports-data/airports.csv"
    touch "$dir/.done"
    echo "[$name] done: $(du -sh "$dir" | cut -f1)"
    continue
  fi

  ref="$(ref_for "$name")"
  echo "[$name] downloading $ref ..."
  curl -fL --retry 3 -C - -H "Authorization: Bearer $TOKEN" \
    -o "$dir/$name.zip" "https://www.kaggle.com/api/v1/datasets/download/$ref"
  echo "[$name] unzipping ..."
  unzip -o -q "$dir/$name.zip" -d "$dir"
  rm "$dir/$name.zip"
  touch "$dir/.done"
  echo "[$name] done: $(du -sh "$dir" | cut -f1)"
done
