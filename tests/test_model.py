"""Tests for the shared feature code and the trained model.

Run: uv run pytest   (model tests are skipped until scripts/train_model.py has run)
"""

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from flightdelay.features import (CATEGORICAL, FEATURE_SETS, LEAKAGE_COLUMNS, MODEL_DIR, build_feature_row,
                                  to_model_frame)
from flightdelay.model import META_FILE, MODEL_FILE, DelayModel

TRAINED = (MODEL_DIR / MODEL_FILE).exists() and (MODEL_DIR / META_FILE).exists()
needs_model = pytest.mark.skipif(not TRAINED, reason="model not trained yet")


def test_no_leakage_column_in_any_feature_set():
    for name, cols in FEATURE_SETS.items():
        assert not LEAKAGE_COLUMNS & set(cols), name


@pytest.fixture(scope="module")
def model() -> DelayModel:
    return DelayModel()


@pytest.fixture(scope="module")
def samples() -> list[dict]:
    return json.loads((MODEL_DIR / META_FILE).read_text())["sample_predictions"]


@needs_model
def test_saved_predictions_reproduce(model, samples):
    for s in samples:
        p = model.predict_proba(pd.DataFrame([s["features"]]))[0]
        assert p == pytest.approx(s["probability"], abs=1e-9)
        assert 0.0 <= p <= 1.0


def _app_row(f: dict) -> pd.DataFrame:
    """Rebuild a test flight through the app's code path (build_feature_row)."""
    day = date(2021, 1, 1)
    while not (day.month == f["month"] and day.isoweekday() == f["day_of_week"]):
        day += timedelta(days=1)
    weather = lambda prefix: {k: f[f"{prefix}_{k}"] for k in
                              ("tmax_c", "tmin_c", "tavg_c", "prcp_mm", "snow_depth_mm", "wind_speed_kmh", "pressure_hpa")}
    return build_feature_row(airline_code=f["airline_code"], origin_airport=f["origin_airport"],
                             dest_airport=f["dest_airport"], flight_date=day, dep_hour=int(f["crs_dep_hour"]),
                             distance_mi=f["distance_mi"], crs_elapsed_min=f["crs_elapsed_min"],
                             origin_weather=weather("origin"),
                             dest_weather=weather("dest") if f["dest_in_scope"] else None,
                             origin_snow_unknown=bool(f["origin_snow_unknown"]))


@needs_model
def test_app_path_matches_training_rows(model, samples):
    for s in samples:
        trained = to_model_frame(pd.DataFrame([s["features"]]), model.features, model.categories)
        served = to_model_frame(_app_row(s["features"]), model.features, model.categories)
        for col in model.features:
            if col in CATEGORICAL:
                assert str(trained[col].iloc[0]) == str(served[col].iloc[0]), col
            else:
                assert np.isclose(trained[col].iloc[0], served[col].iloc[0], atol=1e-4, equal_nan=True), col
        assert model.predict_proba(_app_row(s["features"]))[0] == pytest.approx(s["probability"], abs=1e-6)


@needs_model
def test_contributions_add_up_to_the_prediction(model, samples):
    df = pd.DataFrame([s["features"] for s in samples])
    logit = model.contributions(df).sum(axis=1).to_numpy()
    assert np.allclose(1 / (1 + np.exp(-logit)), model.predict_proba(df))
    factors = model.explain(df.iloc[[0]])
    assert factors["effect_pp"].abs().is_monotonic_decreasing
