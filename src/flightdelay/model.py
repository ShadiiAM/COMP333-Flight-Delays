"""Load the trained delay model, predict probabilities and explain them.

Explanations use LightGBM's exact SHAP values (`pred_contrib=True`), grouped
into human-readable factors and expressed in probability points: the change in
predicted delay probability when that group's contribution is removed.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import MODEL_DIR, to_model_frame

MODEL_FILE = "lgbm_delay.txt"
META_FILE = "model_meta.json"

# Feature -> readable factor shown in the app and in the report.
FACTOR_GROUPS = {
    "airline_code": "Airline",
    "origin_airport": "Departure airport",
    "dest_airport": "Destination airport",
    "distance_mi": "Route length",
    "crs_elapsed_min": "Route length",
    "crs_dep_hour": "Departure time",
    "dep_hour_sin": "Departure time",
    "dep_hour_cos": "Departure time",
    "month": "Season",
    "month_sin": "Season",
    "month_cos": "Season",
    "day_of_week": "Day of week",
    "is_weekend": "Day of week",
    "origin_prcp_mm": "Rain or snowfall at departure",
    "origin_snow_depth_mm": "Snow on the ground at departure",
    "origin_snow_unknown": "Snow on the ground at departure",
    "origin_tmax_c": "Temperature at departure",
    "origin_tmin_c": "Temperature at departure",
    "origin_tavg_c": "Temperature at departure",
    "origin_temp_range_c": "Temperature at departure",
    "origin_wind_speed_kmh": "Wind at departure",
    "origin_pressure_hpa": "Air pressure at departure",
    "dest_in_scope": "Weather at destination",
    "dest_tmax_c": "Weather at destination",
    "dest_tmin_c": "Weather at destination",
    "dest_tavg_c": "Weather at destination",
    "dest_prcp_mm": "Weather at destination",
    "dest_snow_depth_mm": "Weather at destination",
    "dest_wind_speed_kmh": "Weather at destination",
    "dest_pressure_hpa": "Weather at destination",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class DelayModel:
    """The trained LightGBM classifier plus the metadata needed to use it."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        model_path, meta_path = Path(model_dir) / MODEL_FILE, Path(model_dir) / META_FILE
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"model not found in {model_dir} - run: uv run python scripts/train_model.py")
        self.booster = lgb.Booster(model_file=str(model_path))
        self.meta = json.loads(meta_path.read_text())
        self.features: list[str] = self.meta["features"]
        self.categories: dict[str, list[str]] = self.meta["categories"]
        self.threshold: float = self.meta["threshold"]

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return to_model_frame(df, self.features, self.categories)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.frame(df))

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw SHAP values (log-odds) per feature, plus the 'base' column."""
        contrib = self.booster.predict(self.frame(df), pred_contrib=True)
        return pd.DataFrame(contrib, columns=self.features + ["base"], index=df.index)

    def explain(self, df_row: pd.DataFrame) -> pd.DataFrame:
        """Factors for ONE flight, sorted by absolute effect.

        effect_pp = probability with all contributions minus probability
        without this factor's contributions, in percentage points.
        """
        contrib = self.contributions(df_row).iloc[0]
        total = contrib.sum()
        groups = pd.Series({f: FACTOR_GROUPS[f] for f in self.features})
        by_group = contrib[self.features].groupby(groups).sum()
        p_full = _sigmoid(total)
        effect = {g: 100 * (p_full - _sigmoid(total - v)) for g, v in by_group.items()}
        out = pd.DataFrame({"factor": list(effect), "effect_pp": list(effect.values())})
        return out.reindex(out["effect_pp"].abs().sort_values(ascending=False).index).reset_index(drop=True)
