The first issue is **weather availability**: observed daily weather usually includes measurements taken after a flight departs. It therefore does not meet your “known before departure” requirement unless these fields are archived forecasts issued before departure. This matters more than the small number of inconsistent flight records.

I would build a conservative cleaning pipeline first, then evaluate optional changes individually. **The supplied quality statistics cannot establish how much any change will improve F1.** The estimates below are hypotheses for planning experiments, not measured effects.

**1. Recommended cleaning order**

“All rows” below means applying the same feature transformation to training, validation and test, while preserving validation/test flight IDs and labels.

| Priority | Action | Exactly what to do and why | Scope |
|---|---|---|---|
| 1 | Enforce information availability | Establish the prediction time, preferably scheduled departure or a specified lead time. Remove observed same-day weather unless it was available by then; replace it with archived forecasts or appropriately lagged observations if available. Audit whether `Tail_Number` reflects a pre-departure assignment or the final aircraft used. | All rows: features |
| 2 | Freeze evaluation and training eligibility | Save validation/test flight IDs and labels. Start training with precisely the baseline rule: 2018–2019 and non-null `ArrDel15`. Require labels to be binary; investigate unexpected values rather than silently coercing them. | Training eligibility; evaluation checks |
| 3 | Validate the integrated table’s grain | Confirm one intended flight record per row and many-to-one weather joins. Investigate exact duplicates using provenance and flight identity. Do not assume date + route + flight number uniquely identifies a flight. Correct weather join multiplication at its source. | Audit all rows; any row removal restricted to training |
| 4 | Standardize missing values, types and units | Convert documented missing sentinels to NaN. Convert GHCN temperature and precipitation from tenths to °C/mm, as specified in your context. Preserve categorical codes as categories, including leading zeros where meaningful. | All rows: features |
| 5 | Validate schedule fields | Parse `CRSDepTime`/`CRSArrTime`, check legitimate HHMM values, and handle `2400` explicitly. Set invalid/nonpositive `CRSElapsedTime` to NaN. Keep flights with missing schedule values. | All rows: features |
| 6 | Validate weather values | Check source flags, units, station/date keys, impossible values and internal contradictions. Set confirmed invalid cells to NaN; investigate unusual but plausible observations before changing them. | All rows: features |
| 7 | Audit outcome inconsistencies | Use actual flight fields for diagnostics only. Retain labeled flights unless there is persuasive evidence of a corrupt label or unusable record. | Training decisions only; no evaluation changes |
| 8 | Drop unusable and redundant columns | Remove prohibited outcome fields, constants and all-null weather columns. Reduce redundant geographic representations conservatively. | All rows: features |
| 9 | Test optional filling/source fusion | Compare leaving NaN with explicit cross-source fallback or other defensible filling. Fit any learned procedure on training only. | All rows: features; fit on training only |

For join and duplicate checks, do not regenerate the evaluation cohort after cleaning. If an integration defect affects evaluation features, repair the features while retaining the frozen flight identities.

For schedule parsing:

```python
import pandas as pd

def parse_hhmm(series):
    n = pd.to_numeric(series, errors="coerce")
    valid = (
        n.notna()
        & n.eq(n.round())
        & (
            (n.between(0, 2359) & n.mod(100).lt(60))
            | n.eq(2400)
        )
    )
    minutes = ((n // 100) * 60 + n.mod(100)).where(valid)
    return minutes, n.eq(2400).where(valid)

df["scheduled_dep_minutes"], df["dep_is_2400"] = parse_hhmm(
    df["CRSDepTime"]
)
df["scheduled_arr_minutes"], df["arr_is_2400"] = parse_hhmm(
    df["CRSArrTime"]
)

elapsed = pd.to_numeric(df["CRSElapsedTime"], errors="coerce")
df["CRSElapsedTime"] = elapsed.where(elapsed > 0)
```

Here `2400` remains 1,440 minutes, with an explicit indicator. If constructing timestamps, normalize it to midnight on the following date according to BTS documentation. Do not compute scheduled duration by directly subtracting local arrival and departure clock times: time zones, midnight crossings and daylight saving matter.

**2. Missing weather values**

These recommendations apply **only after resolving availability**. Filling an observed end-of-day measurement does not make it available before departure.

LightGBM can learn useful splits involving missing values. Missingness alone is not a reason to impute or remove a flight.

| Source and variable | Recommended default | When filling is worth testing |
|---|---|---|
| GHCN `TMAX`, `TMIN` | Convert to °C; retain NaN. Missingness is negligible. | A valid same-day value from the other source, with compatible availability and station interpretation. |
| GHCN `PRCP` | Convert to mm; retain NaN. **Missing is not zero rainfall.** | Compatible Meteostat precipitation as an explicit fallback. |
| GHCN `EVAP` | Drop: 100% missing. | No filling recommended. A constant fill adds no observed information. |
| Meteostat `avg_temp_c` | Keep NaN, particularly Denver’s 14% gap. | A separately identified approximation from valid minimum/maximum temperature, or training-derived station/month climatology, if validation supports it. |
| Meteostat `min_temp_c`, `max_temp_c` | Keep NaN. Check their ordering. | Compatible GHCN minimum/maximum values as a fallback. The context does not give minimum-temperature missingness; audit it. |
| Meteostat `precipitation_mm` | Keep NaN; preserve genuine zeros. | Compatible GHCN precipitation as a fallback. |
| Meteostat `snow_depth_mm` | Keep NaN, including Boston/Honolulu’s near-total gaps. | Usually little reason to fill. City climate is insufficient evidence that a missing observation equals zero. |
| Meteostat `avg_wind_dir_deg` | Keep NaN. Check source conventions for north, calm and variable winds. | Usually leave missing. If encoding direction as sine/cosine, preserve missingness. |
| Meteostat `avg_wind_speed_kmh` | Keep NaN, including Denver’s gaps. | Training-derived climatology is an optional experiment; filling hides potentially important storm variation. |
| Meteostat `peak_wind_gust_kmh` | Drop: 100% missing in the supplied coverage. | No filling recommended. |
| Meteostat `avg_sea_level_pres_hpa` | Keep NaN; gaps of roughly 0.3–15% are manageable. | Training-derived station/month median, with an imputation flag, as an experiment. |
| Meteostat `sunshine_total_min` | Drop in the conservative version: nearly entirely missing. | Retain separately only if the few observations have credible, useful coverage in training and validation. |
| Meteostat `season` | Treat as categorical; verify its definition. | If it is a documented deterministic function of date, recompute from date. No statistical imputation is needed. |

For destination weather outside the 18-airport scope, **retain NaN** and use a `destination_in_weather_scope` flag. This is structural absence, distinct from a failed measurement at an in-scope airport. Do not fill every out-of-scope destination with one airport’s weather.

Additional checks:

- Negative precipitation, snow depth or wind speed requires checking documented sentinel conventions, then conversion to NaN if invalid.
- Check `TMIN <= TMAX` and `min_temp_c <= max_temp_c`. Investigate contradictions; do not automatically swap values.
- GHCN’s 53.9°C maximum deserves inspection of station, date, flags and units. Its extremeness alone does not prove corruption.
- Do not cap weather at the observed Meteostat ranges. The sources can represent different stations and observations.

**Imputation is worthwhile when it supplies credible information that the model cannot otherwise use.** With both sources already present, LightGBM may obtain much of the fallback benefit itself. Median filling can remove useful missingness information and manufacture “ordinary weather” on days when observations failed.

If using learned filling, fit it on unique training airport-days—not millions of repeated flight rows—and apply the fitted values unchanged to later periods. Do not interpolate through future days.

**3. Inconsistent times, missing arrival delays and extremes**

**The 184 nonzero arithmetic gaps:** audit them; do not automatically drop them.

- For the six gaps of exactly ±1,440 minutes, investigate a day-rollover representation issue.
- For the other 178, inspect which field is wrong, source revisions and whether the discrepancy could change `ArrDel15`.
- A discrepancy in `ActualElapsedTime` does not establish that the target is wrong.
- Do not feed the gap, an inconsistency flag or reconstructed actual values into the classifier: they require post-departure information.

My default experiment retains these labeled training flights. An optional sensitivity experiment can exclude confirmed corrupt training records. Validation/test rows and labels remain fixed.

**Missing `ArrDelay`: use target availability to decide training eligibility.**

Your completed-flight counts imply 81 missing `ArrDelay` values and 81 missing targets. Verify that these are the same records.

- If `ArrDel15` is present, missing `ArrDelay` alone is no reason to discard the row.
- If `ArrDel15` is missing, exclude it from the default training set, matching the baseline.
- The 75 rows with all three required quantities allow a candidate reconstruction:

```python
candidate_arr_delay = (
    df["DepDelay"]
    + df["ActualElapsedTime"]
    - df["CRSElapsedTime"]
)
candidate_target = candidate_arr_delay.ge(15)
```

Treat this as a **separate label-reconstruction experiment**, not a necessary cleaning step. Validate the identity and source conventions first. It adds very few records, and the observed arithmetic exceptions show that reconstruction is not infallible. Never reconstruct or replace frozen validation/test labels.

Cancelled and diverted flights with missing targets must not become negative examples. The measured task concerns the existing labeled cohort; it does not measure cancellation or diversion prediction.

**Extreme delays:** retain them unless source inspection confirms an error. A 2,965-minute delay can be real. Because the target is binary, a 3,000-minute delay carries the same positive label as a 20-minute delay; its magnitude does not dominate a regression loss. Do not trim the 108 delays over 24 hours or the three arrivals more than two hours early merely because they are rare.

**4. Combining the weather sources**

Initially, **keep the useful variables separate**, with clear source and location prefixes:

```text
origin_ghcn_tmax_c
origin_meteostat_max_temp_c
destination_ghcn_prcp_mm
destination_meteostat_precipitation_mm
```

Normalize units, but do not average the sources blindly. GHCN airport-station weather and Meteostat city-station weather can differ legitimately because of location, measurement definitions and daily reporting windows.

The 384 large temperature differences and 196 large precipitation differences are investigation candidates, not automatic grounds to reject either value. Check flags, station mapping and date alignment.

After establishing a valid prediction-time weather source, test a canonical feature such as “GHCN value, otherwise Meteostat,” accompanied by a source flag. Treat this as an optional feature-representation experiment. Do not claim that both sources agreeing proves correctness, or that disagreement identifies which source is wrong.

**5. Columns to drop**

| Columns | Recommendation |
|---|---|
| `Cancelled`, `Diverted`, `DepDelay`, `ArrDelay`, `ActualElapsedTime`, `ArrDel15` | Exclude from predictors. Keep target and diagnostic fields separately. |
| `Flights`, `Duplicate` | Drop after confirming they are constant in the relevant input data. |
| GHCN `EVAP`, Meteostat gust | Drop because entirely missing in the supplied coverage. Check origin and destination representations. |
| Meteostat sunshine | Drop in the conservative pipeline because coverage is almost absent. |
| City/state names and duplicate geographic identifiers | Choose canonical representations. Airport codes usually retain the useful identity without several redundant text/ID versions. |
| Raw HHMM strings | Drop after valid numeric schedule representations are created. |
| `Tail_Number` | Drop if its historical value cannot be shown to represent information available at prediction time. Otherwise retaining versus dropping is an ablation, not an obvious cleaning correction. |

Do **not** automatically drop airline codes, flight numbers, routes or distance because they are identifiers or correlated. They can contain legitimate predictive information.

Similarly, `DistanceGroup`, time blocks, date parts, `season`, and marketing versus operating airline may be redundant, but their removal is a modeling choice. With fixed LightGBM settings, removing redundant columns can still alter training and F1. Do this separately from essential corrections.

**6. Leakage and fair-comparison safeguards**

The main risks are:

- **Within-day leakage:** using observed daily maxima, rainfall totals, average winds or other full-day summaries for a morning departure. A chronological split does not fix this.
- **Historical-record leakage:** assuming a final aircraft assignment or revised schedule was known at the prediction cutoff.
- **Future-derived transformations:** fitting medians, climatologies, station bias corrections, missingness-based selection or learned encoders on 2021 or unused 2020 data.
- **Temporal interpolation:** using observations from subsequent days to fill earlier weather.
- **Outcome-based filtering:** removing “hard” validation/test flights because of delays, cancellations, inconsistency or missing weather.
- **Test-driven iteration:** selecting cleaning rules or thresholds after seeing test F1.

Use 2018–2019 to fit learned transformations. Keep 2020 outside fitting under the stated protocol. Apply fixed transformations to validation/test; choose early stopping and the F1 threshold on validation only.

Weather diagnostics should be calculated at airport-day grain, with origin/destination scope handled explicitly. Also audit the difference between 18 airports and the 15 Meteostat city keys; this could be legitimate shared-city coverage, but should be documented.

Run controlled ablations with the same hyperparameters, random seeds, validation procedure and frozen evaluation cohort. Reselect the threshold on validation for each experiment, as your protocol specifies.

Crucially, if the baseline uses observed same-day weather, report it as an **information-availability violation**. Keep its reported scores for transparency, and establish a second baseline using admissible inputs. An F1 reduction from removing unavailable weather is a correction to the experiment.

**7. Expected F1 effects**

These are **absolute F1 changes**, not percentages. For example, +0.003 would move 0.3539 to 0.3569. Small numerical ranges below are rough planning guesses; the actual direction needs validation. They are not additive.

| Change | Expected direction | Rough expectation |
|---|---|---|
| Replace unavailable same-day observed weather with admissible inputs | Likely lower if observed weather supplied useful future information | Potentially material; no defensible numerical estimate from these summaries |
| Keep the baseline training eligibility and preserve evaluation rows/labels | No change by itself | 0 |
| Correct confirmed join multiplication or substantial duplicate problems | Uncertain; improves data validity | Cannot estimate without knowing whether the defect exists and its extent |
| Consistent numeric parsing and missing-sentinel handling | Neutral to beneficial | Often near zero; potentially larger if important sentinels were treated as real values |
| Convert valid GHCN units only | Essentially unchanged | Approximately 0: positive rescaling preserves tree split ordering, aside from numerical effects |
| Parse schedule strings into meaningful numeric values | Neutral to beneficial | Rough guess: 0 to +0.005 if the baseline representation was poor; little change if already parsed sensibly |
| Set the few invalid scheduled durations to NaN | Essentially unchanged | Likely below 0.001 in magnitude |
| Retain NaN rather than indiscriminately filling weather | Usually competitive; no guaranteed gain | Default preserves the baseline behavior if NaN was already used |
| Optional source fallback or climatological filling | Uncertain | Rough guess: −0.003 to +0.003; validate separately |
| Remove the small set of confirmed corrupt training records | Essentially unchanged; either sign | Likely below 0.001 in magnitude if only these rare records change |
| Add up to 75 reconstructed training labels | Essentially unchanged | Likely below 0.001 in magnitude; not a priority |
| Retain legitimate extreme delays | No change | 0 relative to the baseline’s retention |
| Drop constants/all-null columns | Essentially unchanged | Approximately 0 |
| Drop near-empty sunshine or redundant columns | Usually small; either sign | Rough guess: within ±0.003, with no guaranteed bound |
| Drop `Tail_Number` | Uncertain | Could matter more than routine cleaning; availability and predictive value must be assessed |

For this dataset, the supplied evidence supports **careful validity checks and mostly preserving missing values and labeled rows**. It does not support expecting a substantial F1 gain from deleting outliers, filling every weather gap or removing the few arithmetic inconsistencies.
