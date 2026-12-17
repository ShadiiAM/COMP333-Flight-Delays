Another AI assistant was given the question below and produced the answer that follows it. Act as a critical reviewer.

1. Which of its recommendations are correct and important?
2. Which are wrong, risky or unsupported by the data shown in the question? Explain why, citing the data where possible.
3. What important points did it miss?
4. If you had to merge its answer with your own best judgment, what would the final recommendation be (short list)?

Answer from your own knowledge and the material below only. Answer in Markdown.

=== QUESTION GIVEN TO THE OTHER ASSISTANT ===

I am a university student building a data science pipeline for a course project. I need your help with the **testing and verification** stage: how to prove that the pipeline and its reported results are correct.

**The pipeline.**
1. **Raw data:** 6 public sources (BTS on-time flights, Meteostat and NOAA GHCN daily weather, OurAirports, two Kaggle tables), about 11 GB, loaded into DuckDB and filtered to 2018-2021 and 18 departure airports (6.25 M flights).
2. **Integration:** airports to the nearest weather station by coordinates; cities to Meteostat by (city, state); one weather row per airport per day; flights joined to origin and destination weather by (airport, date).
3. **Cleaning:** unit conversion, plausibility ranges, source fallback (GHCN first, Meteostat second), imputation of a few weather gaps, repair or exclusion of flights with contradictory time columns (training rows only).
4. **Transformation:** time parsing, cyclic encodings, calendar/holiday features, route, schedule congestion counts, weather interactions.
5. **Feature selection**, then **LightGBM**, with a time split: train 2018-2019, validation Jan-Jun 2021, test Jul-Dec 2021. Threshold tuned on validation. Main metric: F1 of the delayed class.
6. **The same pipeline exists twice:** as SQL (DuckDB, the original) and as a pandas re-implementation that also runs in a Google Colab notebook from compact Parquet extracts. A Streamlit app recomputes the features for a single flight entered by a user and calls the saved model.
7. **Reported results:** an improvement table (baseline on raw data, then after cleaning, transformation and feature selection, each retrained) and a comparison against an LLM that predicts the labels directly from the data.
8. **LLM involvement:** two LLMs gave advice at every stage, and some of their claims were adopted after checking.

**Please answer:**
1. Which automated tests would you write, grouped as data tests (schema, row counts, keys, ranges), unit tests (single functions), integration/parity tests (SQL vs pandas, training vs app features) and model tests (leakage, reproducibility, sanity)? Be specific: what each test asserts.
2. How can I prove there is no target leakage, both from post-departure columns and from the validation/test period (e.g. statistics computed over all years)?
3. How should I check that the improvements in the table are real and not noise, given differences of 0.003-0.01 in F1?
4. How do I verify that the Colab notebook reproduces the local results?
5. How should claims made by an LLM (about the data, about units, about what a column means) be verified before they are acted on?
6. What would convince a sceptical grader that the final reported numbers are trustworthy? Give a short checklist.

Answer in Markdown, with pytest snippets where they help. Be concrete.

=== THE OTHER ASSISTANT'S ANSWER ===

# Testing and Verification Plan for the Flight-Delay Pipeline

Column names below follow the BTS schema (`FlightDate`, `CRSDepTime`, `DepDelay`, `ArrDel15`, …). Rename them to match your tables. Snippets assume a `conftest.py` that provides these fixtures:

```python
# conftest.py
import duckdb, pandas as pd, pytest
from pathlib import Path

DB = Path("data/pipeline.duckdb")

@pytest.fixture(scope="session")
def con():
    c = duckdb.connect(str(DB), read_only=True)
    yield c
    c.close()

@pytest.fixture(scope="session")
def sample_raw(con):
    # Small, fixed, stratified sample (by year x origin) for fast parity tests
    return con.execute("""
        SELECT * FROM flights_filtered
        USING SAMPLE reservoir(50000 ROWS) REPEATABLE (42)
    """).df()
```

Use two pytest markers. `@pytest.mark.slow` is for full-data checks and runs before submission. Unmarked tests run on the sample in seconds.

---

## 1. Automated tests

### 1a. Data tests (schema, row counts, keys, ranges)

| Test | Asserts |
|---|---|
| Raw file integrity | SHA-256 of each downloaded file matches a committed `data/manifest.json`. This proves you and the grader use the same 11 GB. |
| Schema | Every stage table has exactly the expected columns and dtypes. Compare against a committed schema dict. |
| Filter scope | `MIN(FlightDate) >= 2018-01-01`, `MAX <= 2021-12-31`. `COUNT(DISTINCT Origin) = 18` and the set equals your list. Total = 6.25 M (exact number, not approx). |
| No 2020 in model data | The split column only takes values {train, val, test}, and 2020 rows are absent or explicitly excluded. |
| Join does not fan out | Row count before and after each weather join is identical. This is the most common silent bug: a duplicate `(airport, date)` weather row duplicates flights. |
| Weather key uniqueness | `(airport, date)` is unique in the daily weather table. |
| Weather coverage | Every `(origin, date)` in flights has a weather row. The share of rows using a Meteostat fallback or imputation is reported and below a threshold you choose. |
| Station mapping | Every airport maps to exactly one station, and the nearest-station distance is under e.g. 50 km. Log the max. |
| City mapping | Every `(city, state)` match is unique. Unmatched cities are listed, not silently dropped. |
| Ranges after cleaning | Temp in [-50, 50] °C, precip >= 0 and < 500 mm/day, wind in [0, 200] km/h, `Distance > 0`, `CRSDepTime` in [0, 2400]. |
| Label | `ArrDel15` (or your target) is in {0, 1} and never null in model data. Cancelled/diverted rows are handled by a documented rule. Class balance per split is logged and inside a plausible band. |
| Flight key | `(FlightDate, Reporting_Airline, Flight_Number, Origin, CRSDepTime)` is unique. No flight appears in two splits. |

```python
import pytest

EXPECTED_ORIGINS = {"ATL","ORD","DFW", ...}  # your 18

def test_filter_scope(con):
    r = con.execute("""
        SELECT MIN(FlightDate), MAX(FlightDate), COUNT(DISTINCT Origin), COUNT(*)
        FROM flights_filtered""").fetchone()
    assert str(r[0]) >= "2018-01-01" and str(r[1]) <= "2021-12-31"
    origins = {o for (o,) in con.execute("SELECT DISTINCT Origin FROM flights_filtered").fetchall()}
    assert origins == EXPECTED_ORIGINS
    assert r[3] == 6_250_123          # exact count, committed

def test_weather_key_unique(con):
    dup = con.execute("""
        SELECT airport, date, COUNT(*) c FROM weather_daily
        GROUP BY ALL HAVING c > 1""").df()
    assert dup.empty, dup.head()

@pytest.mark.parametrize("before,after", [
    ("flights_filtered", "flights_with_origin_wx"),
    ("flights_with_origin_wx", "flights_with_both_wx"),
])
def test_join_no_fanout(con, before, after):
    n0 = con.execute(f"SELECT COUNT(*) FROM {before}").fetchone()[0]
    n1 = con.execute(f"SELECT COUNT(*) FROM {after}").fetchone()[0]
    assert n0 == n1

def test_no_flight_in_two_splits(con):
    n = con.execute("""
        SELECT COUNT(*) FROM (
          SELECT FlightDate, Reporting_Airline, Flight_Number, Origin, CRSDepTime
          FROM model_data GROUP BY ALL HAVING COUNT(DISTINCT split) > 1)""").fetchone()[0]
    assert n == 0

def test_split_boundaries(con):
    df = con.execute("SELECT split, MIN(FlightDate) lo, MAX(FlightDate) hi FROM model_data GROUP BY split").df().set_index("split")
    assert str(df.loc["train","hi"]) <= "2019-12-31"
    assert str(df.loc["val","lo"]) >= "2021-01-01" and str(df.loc["val","hi"]) <= "2021-06-30"
    assert str(df.loc["test","lo"]) >= "2021-07-01"
```

For a declarative option, Pandera (for pandas) or plain SQL assertions work well. Keep the assertions in one place so SQL and pandas are checked by the same rules.

### 1b. Unit tests (single functions)

Test the edge cases, not just the happy path.

```python
import numpy as np, pandas as pd, pytest
from pipeline.transform import parse_hhmm, cyclic, haversine_km, ghcn_to_si, holiday_features

@pytest.mark.parametrize("raw,expected_min", [
    (0, 0), (5, 5), (59, 59), (100, 60), (1345, 13*60+45),
    (2359, 23*60+59), (2400, 0),          # BTS uses 2400 for midnight
])
def test_parse_hhmm(raw, expected_min):
    assert parse_hhmm(raw) == expected_min

def test_parse_hhmm_nan():
    assert pd.isna(parse_hhmm(np.nan))

def test_parse_hhmm_rejects_invalid():
    with pytest.raises(ValueError):
        parse_hhmm(1275)                  # minute 75 is impossible

def test_cyclic_unit_circle_and_wraparound():
    s, c = cyclic(np.arange(1440), period=1440)
    assert np.allclose(s**2 + c**2, 1)
    # 23:59 must be close to 00:00
    assert np.hypot(s[1439]-s[0], c[1439]-c[0]) < 0.01

def test_haversine_known_distance():
    # JFK -> LAX ~ 3983 km
    assert haversine_km(40.6413, -73.7781, 33.9416, -118.4085) == pytest.approx(3983, rel=0.01)

def test_ghcn_units():
    # GHCN-Daily stores TMAX/TMIN in tenths of °C and PRCP in tenths of mm
    out = ghcn_to_si(pd.DataFrame({"TMAX":[250], "PRCP":[127]}))
    assert out.loc[0,"tmax_c"] == 25.0 and out.loc[0,"prcp_mm"] == 12.7

def test_source_fallback_prefers_ghcn():
    from pipeline.clean import merge_weather
    g = pd.DataFrame({"airport":["X"],"date":["2019-01-01"],"tmax_c":[np.nan]})
    m = pd.DataFrame({"airport":["X"],"date":["2019-01-01"],"tmax_c":[3.0]})
    out = merge_weather(g.assign(tmax_c=[5.0]), m)
    assert out.tmax_c.iloc[0] == 5.0           # GHCN wins
    out = merge_weather(g, m)
    assert out.tmax_c.iloc[0] == 3.0           # fallback used
    assert out.tmax_source.iloc[0] == "meteostat"

def test_holidays():
    f = holiday_features(pd.to_datetime(["2019-12-25","2019-11-28","2019-03-05"]))
    assert f.is_holiday.tolist() == [1,1,0]    # Christmas, Thanksgiving 2019

def test_congestion_counts_use_scheduled_times_only():
    from pipeline.transform import congestion_counts
    df = pd.DataFrame({"Origin":["A"]*3, "FlightDate":["2019-01-01"]*3,
                       "CRSDepTime":[800, 815, 1200], "DepTime":[1300, 815, 1200]})
    out = congestion_counts(df, window_min=60)
    # actual DepTime must not affect the count: 08:00 and 08:15 are in the same hour
    assert out.sched_dep_same_hour.tolist() == [2, 2, 1]
```

Also unit-test these:
- The repair rule for contradictory times, with one fixture per contradiction type.
- Plausibility clipping: values outside the range become NaN rather than being clipped silently, if that is your rule.
- Imputation fills only the intended columns.
- Overnight arrivals (scheduled arrival < departure → next day).

### 1c. Integration / parity tests

**SQL vs pandas.** Run both implementations on the same fixed raw sample and compare the final feature tables row by row.

```python
from pipeline import sql_pipeline, pandas_pipeline

KEY = ["FlightDate","Reporting_Airline","Flight_Number","Origin","CRSDepTime"]

def test_sql_pandas_parity(con, sample_raw):
    a = sql_pipeline.build_features(con, sample_raw).sort_values(KEY).reset_index(drop=True)
    b = pandas_pipeline.build_features(sample_raw).sort_values(KEY).reset_index(drop=True)
    assert set(a.columns) == set(b.columns)
    assert len(a) == len(b)
    b = b[a.columns]
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-6, rtol=1e-6)
```

`assert_frame_equal` stops at the first differing column. While debugging, a per-column mismatch report helps more: name, number of rows differing, and the first 5 keys. Typical causes are:
- NaN vs NULL semantics.
- Integer division.
- Timezone or date casting.
- Rounding differences.
- `ORDER BY` ties in window functions such as congestion counts.

Also run parity on the full data once (`@pytest.mark.slow`) and assert the same model metrics.

**Training vs app (training–serving skew).** Take ~1 000 test-set flights. Feed only the *raw inputs a user would type* into the Streamlit feature function. Then compare with the rows of the training feature matrix.

```python
from app.features import features_for_single_flight   # the function Streamlit calls
import lightgbm as lgb

def test_app_features_match_training(test_feature_matrix, test_raw_rows):
    model = lgb.Booster(model_file="models/final.txt")
    for _, raw in test_raw_rows.sample(1000, random_state=0).iterrows():
        app_row = features_for_single_flight(**raw[APP_INPUT_FIELDS].to_dict())
        ref = test_feature_matrix.loc[raw.flight_id, model.feature_name()]
        pd.testing.assert_series_equal(app_row[model.feature_name()].iloc[0], ref,
                                       check_names=False, atol=1e-6)
        assert model.predict(app_row[model.feature_name()])[0] == pytest.approx(
               model.predict(ref.to_frame().T)[0], abs=1e-9)
```

Watch for features the app *cannot* know from one user-entered flight. Schedule congestion counts are one example. The app needs the published schedule to compute them, or it imputes them. If it imputes, this test will fail, and that failure is real. Document the difference and measure its effect on the predictions.

Also assert that the app uses the exact feature list and order from the saved model (`model.feature_name()`), and that categorical levels and encodings are loaded from the same saved artifact.

### 1d. Model tests

| Test | Asserts |
|---|---|
| Feature whitelist | Model features ⊆ an approved list. A forbidden list (below) has an empty intersection with the features. |
| Fit-on-train-only | Training features are unchanged when val/test data are perturbed (see §2). |
| Reproducibility | Training twice with the same seed gives identical predictions, or max abs diff < 1e-9. |
| Beats trivial baselines | Test F1 > F1 of "always predict delayed" and > a simple logistic regression or a "historical route delay rate" baseline. |
| Label shuffle | Training on shuffled labels gives test F1 ≈ the trivial baseline. If it is much higher, the pipeline or the evaluation is broken. |
| Threshold provenance | The saved threshold equals the argmax F1 on *validation* (recomputed in the test). |
| Single-feature leakage scan | No single feature has AUC > ~0.85 against the label on train. Anything that high is investigated. |
| Sanity of behaviour | Predicted delay probability is higher, on average, for heavy-precip days vs dry days and for evening vs early-morning departures. These are directional checks on held-out data, not strict monotonicity. |
| Prediction distribution | Predicted positive rate on test is within a few points of the val rate. NaN predictions = 0. |

```python
FORBIDDEN = {"DepTime","DepDelay","DepDelayMinutes","DepDel15","TaxiOut","WheelsOff",
             "WheelsOn","TaxiIn","ArrTime","ArrDelay","ArrDelayMinutes","ActualElapsedTime",
             "AirTime","CarrierDelay","WeatherDelay","NASDelay","SecurityDelay",
             "LateAircraftDelay","Cancelled","CancellationCode","Diverted","DivArrDelay"}

def test_no_forbidden_features():
    feats = set(lgb.Booster(model_file="models/final.txt").feature_name())
    bad = {f for f in feats if any(f.startswith(x) or x in f for x in FORBIDDEN)}
    assert not bad, bad

def test_reproducible(train_val):
    p1 = train_model(*train_val, seed=42).predict(X_test)
    p2 = train_model(*train_val, seed=42).predict(X_test)
    assert np.array_equal(p1, p2)

def test_label_shuffle_kills_signal(train_val, X_test, y_test):
    Xtr, ytr, Xva, yva = train_val
    rng = np.random.default_rng(0)
    m = train_model(Xtr, rng.permutation(ytr), Xva, yva, seed=0)
    f1 = f1_at_best_val_threshold(m, Xva, yva, X_test, y_test)
    trivial = f1_score(y_test, np.ones_like(y_test))
    assert f1 <= trivial + 0.02
```

For reproducibility, set these LightGBM parameters: `seed`, `deterministic=True`, `force_row_wise=True` (or `force_col_wise`), and a fixed `num_threads`. Pin the LightGBM version.

---

## 2. Proving there is no target leakage

### 2a. Post-departure columns

1. **Feature provenance table.** For every model feature, list: name, source columns, and *when it is known* relative to scheduled departure. Commit it as `features.yaml`. A test asserts that every model feature has an entry, and that every entry's `known_at` is `"before_departure"`.
2. **Forbidden-column test.** The test above runs against the *saved model*, not just the code.
3. **Lineage check in SQL.** Grep the feature SQL and pandas code for forbidden column names. Allow them only inside the cleaning step that repairs or drops *training* rows, and in label construction. A simple test can enforce this: parse the files and assert forbidden names appear only in `label.sql` and `clean_train_rows.sql`.
4. **Single-feature AUC scan and importance review.** If the top feature by gain is something like a time difference or a "repair flag", investigate it.
5. **Training-row exclusion.** You exclude contradictory rows using actual times, but only in training. Assert that the val/test row count equals the row count *before* cleaning, minus only the rows with a missing label. Otherwise you evaluated on a test set filtered with post-departure information.

**Subtle leak worth discussing in the report: same-day daily weather.** A daily total (precipitation, max wind, snowfall) for the departure date includes hours *after* departure. For a 07:00 flight it includes the evening storm. So your model behaves as if it had a perfect same-day forecast. Destination weather has the same issue. To handle it, do one of the following:
- (a) Use the previous day's weather as a strict no-leak variant and report both numbers.
- (b) State explicitly that the model assumes a perfect daily forecast.

The gap between (a) and the main model tells the grader how much the main result depends on that assumption. This is the single most likely objection a sceptical grader will raise.

### 2b. Leakage from the validation/test period

Any *fitted* quantity must be computed from training rows only. Fitted quantities include:
- imputation medians or means
- scaler stats
- target or frequency encodings of route/airline
- historical route delay rates
- category level lists
- feature selection
- threshold
- outlier bounds derived from quantiles
- early-stopping choice

The early-stopping choice is fitted on val, which is fine. Test-period data must never be used.

**The perturbation test** is the strongest evidence. Corrupt all 2021 rows (labels, weather, delays) and rebuild the training features. They must be byte-identical.

```python
def test_train_features_independent_of_future(raw_sample):
    base = build_features(raw_sample)
    corrupted = raw_sample.copy()
    fut = corrupted.FlightDate >= "2020-01-01"
    rng = np.random.default_rng(0)
    corrupted.loc[fut, "ArrDel15"] = rng.integers(0, 2, fut.sum())
    for col in ["prcp_mm","tmax_c","wspd_kmh"]:
        corrupted.loc[fut, col] = rng.normal(0, 100, fut.sum())
    corrupted.loc[fut, "ArrDelay"] = rng.normal(0, 500, fut.sum())

    rebuilt = build_features(corrupted)
    tr = base.split == "train"
    pd.testing.assert_frame_equal(base[tr], rebuilt[tr])
```

Do the same for *test* rows vs *val* features, so test data cannot influence the threshold or val features. Also do it for the artifacts: the imputation values, the encodings and the selected feature list saved during training must be unchanged after corrupting test rows.

Additional checks:
- **Feature selection** runs only on train (or train + val). The test asserts that the selected list is identical when test rows are removed from the input entirely.
- **Threshold** is computed on val predictions only (recompute it in the test).
- **Rolling or "historical" features** (e.g., route delay rate) use only data strictly before the flight date, or only the training years. A unit test should construct a case where a future delay would change the value.
- **Red flag check.** Test F1 much higher than val F1 (2021 H2 vs H1) deserves an explanation. Seasonality is possible, but so is leakage.

---

## 3. Are 0.003–0.01 F1 improvements real?

At this size, a 0.003 gap is very likely within noise, and you should say so if the analysis shows it. There are three noise sources.

**(a) Test-sample noise → paired block bootstrap.** Evaluate both models on the *same* resampled test rows and bootstrap the *difference*. Flights on the same day share weather and congestion, so they are not independent. Resample **days** (or day × origin), not individual flights. Otherwise the CI will be too narrow.

```python
def paired_block_bootstrap_f1(y, p_a, thr_a, p_b, thr_b, dates, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    yhat_a, yhat_b = p_a >= thr_a, p_b >= thr_b
    df = pd.DataFrame({"y":y, "a":yhat_a, "b":yhat_b, "d":dates})
    groups = {d: idx for d, idx in df.groupby("d").indices.items()}
    days = np.array(list(groups))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([groups[d] for d in rng.choice(days, len(days), replace=True)])
        s = df.iloc[idx]
        diffs[i] = f1_score(s.y, s.b) - f1_score(s.y, s.a)
    return diffs.mean(), np.percentile(diffs, [2.5, 97.5])
```

**(b) Training randomness → repeat with seeds.** Retrain each configuration (raw / cleaned / transformed / selected) with 5–10 seeds, keeping bagging and feature fraction active so that the seed matters. Re-tune the threshold on val for each run. Report mean ± sd of test F1 per row of the table. An improvement smaller than about 2 × the seed sd is not distinguishable from noise.

**(c) Threshold choice.** F1 is sensitive to the threshold. Also report PR-AUC (threshold-free) for each row. Optionally report F1 at a common, fixed threshold. If an improvement shows in F1 but not in PR-AUC, it is probably a threshold effect.

**Reporting.** Replace the single-number table with something like:

| Stage | Test F1 (mean ± sd over 10 seeds) | PR-AUC | ΔF1 vs previous (95% block-bootstrap CI) |
|---|---|---|---|
| Raw | 0.412 ± 0.002 | … | – |
| + Cleaning | 0.418 ± 0.002 | … | +0.006 [+0.001, +0.011] |
| + Transformation | … | … | … |

Interpret any CI containing 0 as "no detectable improvement". That is a legitimate finding. Do not tune anything after looking at test results; otherwise the CIs are invalid.

Make sure every row is evaluated on the **same test rows**. If "raw" drops rows with missing weather while "cleaned" imputes them, the test sets differ and the comparison is meaningless. Add a test asserting the test `flight_id` sets are identical across all stages.

**LLM comparison.** The LLM was probably run on a subsample (cost). Evaluate LightGBM on *exactly the same subsample* and bootstrap the paired difference there. With a few hundred rows the CI will be wide, so report it. Also:
- Log the prompt, model ID, temperature and date.
- Run it twice to measure the LLM's own nondeterminism.
- Make sure the prompt does not include post-departure columns (same whitelist).
- Count unparseable answers as a separate category rather than dropping them.

---

## 4. Verifying the Colab notebook reproduces local results

1. **Extract integrity.** When you create the Parquet extracts locally, write a manifest containing:
   - row count per split
   - SHA-256 per file
   - a content fingerprint per table: sorted by key, `pd.util.hash_pandas_object(df).sum()`, or per-column sums/min/max

   The first notebook cell recomputes these and `assert`s equality. This also catches truncated uploads.
2. **Same code, not a copy.** The notebook should `pip install` or import your `pipeline` package (e.g., from a zip or git commit) rather than contain pasted code. Print the commit hash or package version in the notebook.
3. **Pinned environment.** Use a `requirements.txt` with exact versions, at least `lightgbm`, `pandas`, `numpy`, `scikit-learn`, `pyarrow`. Print `python --version` and the versions. LightGBM results can differ between versions and thread counts. Set `num_threads` explicitly and `deterministic=True`.
4. **Compare artifacts, not just the final number.** Both local and Colab runs write a `run_report.json` containing:
   - the hash of the feature matrix per split
   - the selected feature list
   - the best iteration
   - the threshold
   - the hash of the test predictions rounded to 1e-6
   - the metrics

   A local script `compare_runs.py local.json colab.json` diffs them field by field. Identical hashes up to the predictions mean the result is identical, not merely "close". If only the predictions differ, look at version and threads. If the features differ, the extracts or code differ.
5. **Clean execution.** Use "Restart runtime → Run all" in Colab. Locally, execute the same notebook headlessly with `papermill` or `jupyter nbconvert --execute`, so the notebook itself is tested, not just the scripts. Save the executed notebook with outputs.
6. **Tolerance policy, decided in advance.** Feature hashes must be equal. Metrics must be equal to 1e-4. Anything else is investigated.

If the extracts are a *subset* of the full data (e.g., fewer columns or sampled rows), state that clearly. Then the reproduction claim is "Colab reproduces the local result on the extract". Separately show that the local pipeline on the extract gives the same numbers as Colab.

---

## 5. Verifying LLM claims before acting on them

Treat every LLM statement as a **hypothesis** with three required pieces: a primary source, a data check, and a test that stays in the repo.

**Process (keep a `claims_log.md` table):**

| # | Claim (verbatim) | LLM | Primary source checked | Empirical check | Result | Action / test |
|---|---|---|---|---|---|---|
| 1 | "GHCN PRCP is in mm" | A | GHCN-Daily readme | median raw PRCP on rainy days ≈ 50–100 → tenths of mm | **False** (tenths of mm) | `test_ghcn_units` |
| 2 | "CRSDepTime is UTC" | B | BTS field description | departure-hour histogram peaks 6–8 am local | **False** (local time) | `test_dep_hour_distribution` |

The rows above are illustrative. Fill in your own claims.

**Verification steps by claim type:**
- **Units.**
  - Check the official documentation: GHCN-Daily readme, the Meteostat docs (daily `wspd` is km/h, `prcp` mm, `tavg` °C), and the BTS "Reporting Carrier On-Time Performance" field definitions.
  - Then check the data. Is the distribution physically plausible in the claimed unit? Compare the same airport-day across GHCN and Meteostat: if units are correctly converted, temperatures should agree within ~1–2 °C. A ratio near 10 or a factor of 1.8 reveals the bug. This cross-source agreement check is an excellent automated test.
- **Column meaning.**
  - Read the official definition.
  - Test the implied identity on the data, for example:
    - `ArrDelay ≈ ArrTime − CRSArrTime` (mod midnight)
    - `ArrDel15 == (ArrDelay >= 15)`
    - cancelled flights have null `ArrDel15`
    - `DepDelay` can be negative (early departures)

  The share of rows satisfying the identity goes in the log.
- **Claims about the data** (e.g., "column X has no missing values", "2021 has the same airports"). Run the query yourself and log the query and its output. Never accept a number the LLM did not compute from your data.
- **Methodological advice** (e.g., "impute with median", "use target encoding"). Accept it only if it passes the leakage tests in §2 and shows a measurable improvement under the procedure in §3.

**Rules:**
- An LLM's agreement with another LLM is not verification. Both can repeat the same misconception.
- Ask the LLM for a *source*, then open that source yourself. LLMs can cite documentation that does not say what they claim.
- Every adopted claim becomes an assertion in the test suite. If the claim is later found wrong, a test should fail.
- Record rejected claims too. They show the grader that you checked rather than accepted.

---

## 6. Checklist for a sceptical grader

- [ ] **Data provenance:** download URLs and dates, SHA-256 manifest of raw files, exact row counts at every stage (raw → filtered → joined → model data → per split), shown as a funnel table.
- [ ] **Test suite passes:** `pytest` output (including `-m slow`) attached, covering data, unit, parity and model tests.
- [ ] **SQL ≡ pandas:** parity test on the sample and on the full data. Identical metrics from both implementations.
- [ ] **No leakage:**
  - feature provenance table
  - forbidden-feature test on the saved model
  - future-perturbation test
  - label-shuffle test
  - same-day weather assumption stated, with a previous-day-weather variant reported
- [ ] **Clean split:** split boundaries asserted, no shared flights, threshold and feature selection fit on train/val only, test set touched once, and the same test rows across all table rows.
- [ ] **Uncertainty:** each table row has mean ± sd over seeds plus a paired block-bootstrap CI for each Δ. PR-AUC is reported next to F1. Differences inside the CI are described as non-significant.
- [ ] **Baselines:** majority/all-positive, a simple model, and the LLM on an identical subsample with the prompt and settings logged.
- [ ] **Reproducibility:**
  - pinned environment
  - seeds and `deterministic=True`
  - Colab `run_report.json` matches the local one (feature hashes, threshold, prediction hash, metrics)
  - executed notebook with outputs
- [ ] **App consistency:** training-vs-app feature parity test, with any feature the app has to approximate documented.
- [ ] **LLM claims log:** every adopted and rejected claim, with source, check and linked test.
- [ ] **One command:** `make all` (or a script) rebuilds everything from raw files to the final table, so the grader can rerun it.
