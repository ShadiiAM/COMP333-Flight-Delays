# Critical review of the other assistant's cleaning answer

## 1. Correct and important recommendations

| Recommendation | Why it holds |
|---|---|
| **Freeze validation/test flights and labels; cleaning touches only training rows and feature values** | This is required by the protocol. Without it, the comparison with the baseline (F1 0.3539) is invalid. |
| **Keep the baseline training eligibility (2018–2019, non-null `ArrDel15`)** | Cancelled (134,235) and diverted (14,311) flights have no `ArrDel15`. Treating them as "on time" would inject false negatives. |
| **Retain extreme delays** | The target is binary. A 2,965-minute delay is just one more positive label, and trimming the 108 rows over 24 h cannot help a classifier. The 3 rows below −2 h are labelled 0 either way. |
| **Do not auto-drop the 184 arithmetic-gap rows; never use gap or reconstruction as a feature** | 184 of ~6.1 M rows is negligible. Any "inconsistency" flag is built from post-departure fields, so it would leak. |
| **Reconstructing the 75 labels is optional and negligible** | It notes correctly that 81 completed flights lack both `ArrDelay` and `ArrDel15`. 75 of them could be rebuilt from `DepDelay + ActualElapsedTime − CRSElapsedTime`, which is far too few to matter. |
| **Prefer NaN over blanket imputation for LightGBM; missing PRCP ≠ 0** | This is correct, and median-filling can erase informative missingness. |
| **Fit any learned imputation on unique training airport-days, not flight rows; no interpolation across future days** | This is a correct and subtle leakage and weighting point. |
| **Drop `EVAP` (100 % null), gust (100 % null), sunshine (≥99 % null), `Flights`, `Duplicate`, and outcome columns** | These follow directly from the data context. |
| **Unit conversion of GHCN does not change tree splits** | This is correct, because positive rescaling is monotonic. Its F1 effect is about 0, so it is only for readability. |
| **Out-of-scope destination weather: keep NaN and add an in-scope flag** | Structural absence differs from a failed measurement. |
| **Parse `CRSDepTime`/`CRSArrTime`, handle `2400`, and set the 5 non-positive/NULL `CRSElapsedTime` values to NaN** | The code is correct. LightGBM cannot use 'HHMM' text sensibly. |
| **Keep the sources separate first, with prefixed names; do not average blindly** | This is reasonable as a starting point. |

## 2. Wrong, risky or unsupported recommendations

1. **Priority 1, "remove observed same-day weather", contradicts the task specification.**
   - The question states that inputs *may* use "the day's weather at the origin airport…". The instructor has defined that as admissible.
   - The temporal caveat is real: a daily total includes hours after a morning departure. It belongs in the report's limitations section, not at the top of the cleaning plan.
   - Replacing weather with archived forecasts is out of scope for a cleaning stage, and no forecast data exists in the project.
   - Labelling the baseline an "information-availability violation" and building a second baseline is scope creep. Followed literally, it would lower F1 and depart from the assignment.

2. **The 53.9 °C GHCN `TMAX` is treated as possibly real. The data says otherwise.**
   - `tmax_max` = 539 tenths = 53.9 °C.
   - The hottest scoped city is Phoenix, whose all-time record is about 50 °C. Meteostat's maximum over the same days is 47.8 °C.
   - This value is an error. Set it to NaN or fall back to Meteostat. "Extremeness alone does not prove corruption" is too lenient when an independent source and climate records both rule it out.

3. **"City climate is insufficient evidence that missing snow depth equals zero" is too dogmatic.**
   - Honolulu (99.9 % null), and to a large degree Phoenix (7.3 %) and Sacramento (16.9 %), effectively never have snow on the ground. Filling 0 there is factually correct.
   - It also makes the NaN branch mean "unknown" only for snowy cities such as Boston (99.3 % null), where NaN *should* stay.

4. **Its priority order does not match the evidence.**
   - Step 3 (grain/duplicate audit, join multiplication) gets high priority with no supporting data. The weather table is exactly 18 × 1,461 = 26,298 airport-days, and `Duplicate` is constant.
   - Steps 4 and 6 (sentinels, negative values, source flags) are generic checklists. A cheap row-count assertion is enough.
   - Meanwhile the data-supported weather problems are not prioritized: the 53.9 °C value, Denver's 14 % gaps, and the 384 large source disagreements.

5. **Its F1 predictions mostly dodge the question.**
   - "No defensible numerical estimate" for its own top item is not an answer. The question asked for rough magnitudes and permitted uncertainty.
   - It never states the key fact: almost every flight-level fix touches fewer than about 300 of roughly 3 M training rows. Those fixes are certainly below measurement noise.

6. **It is ambivalent about `Tail_Number`, where the data supports a clearer call.**
   - In BTS, `Tail_Number` is the aircraft that actually flew, which is assigned or swapped close to departure.
   - Its 50,233 nulls are plausibly concentrated among the 134,235 cancelled flights. This is checkable in one line, and if true it makes missingness a leak proxy.
   - It is also a very-high-cardinality ID that will not generalise from 2018–19 to 2021.
   - **Drop it** by default.

## 3. Important points it missed

- **Where the weather gaps fall in time.**
  - Denver (14 % avg_temp, wind and pressure), Columbus (14 % pressure) and Sacramento (15 % pressure) are each probably a contiguous block.
  - If a block falls in 2021 but not 2018–19, or the reverse, LightGBM's NaN branch is learned on one regime and applied to another. That is exactly the case where imputation is worth it.
  - Denver is a large hub, so this affects many flights. It is the most consequential cleaning issue in the data.
- **Cheap, high-quality fills exist and should be used.**
  - Denver `avg_temp_c` can be filled as (min+max)/2, since `max_temp_c` has 0 % nulls.
  - GHCN↔Meteostat cross-filling closes temperature gaps completely (`tmax_missing_in_both` = 0) and precipitation gaps to 1 airport-day.
  - Wind and pressure have no second source here, so leave them as NaN.
- **The sources are nearly redundant.** The mean absolute TMAX difference is 0.35 °C. The 384 days with >5 °C difference (1.5 %) are more likely date-window misalignment or single bad values than real disagreement. Keeping both temperature series doubles the columns for little signal. A coalesced "airport temperature" (GHCN first, Meteostat fallback) is the sensible default. Meteostat-only variables (wind, pressure, snow) must be kept, because wind is among the most delay-relevant weather inputs.
- **The 15-city vs 18-airport mismatch.** Either some airports share a city station (e.g. Washington), or about 3 airports have no Meteostat data at all. The latter means 100 % NaN wind for them, which should be checked and documented.
- **GHCN `PRCP` units are confirmed by the data.** `prcp_max` 2012 only makes sense in tenths of mm, since 201.2 mm exactly matches Meteostat's maximum. 2,012 mm in a day would exceed the world record.
- **Accounting gap in the arithmetic table.**
  - gap=0 + 1440 + other + null cases = 6,098,145, which is about 122 short of 6,098,267.
  - The difference is the completed flights with missing `DepDelay` (126 in total) or `ActualElapsedTime` (1).
  - It is harmless, but these rows keep their labels and should stay.
- **`Year` and the time split.** `Year` takes only 2018 and 2019 in training, so every 2021 row lands on the "≥2019" side of any split. This is meaningless at best. Drop `Year`, and keep month, day-of-week and day-of-month.
- **Measurement noise.** With about 159 k positives in the test set, the F1 standard error is roughly ±0.001–0.002. Threshold re-selection adds further variance. A bootstrap CI or a repeated baseline run should establish a noise floor, otherwise ±0.001 changes will be over-interpreted.
- **Redundant ID columns.** `OriginAirportID`, `OriginAirportSeqID`, `OriginCityMarketID`, city and state names all encode the airport code. Drop them or keep one. The answer only gestured at this.

## 4. Merged final recommendation

1. **Freeze** validation/test IDs and labels. Training = 2018–19 with non-null `ArrDel15`. Never drop or relabel evaluation rows. *(ΔF1 = 0)*
2. **Drop columns:** outcome fields, `Flights`, `Duplicate`, `EVAP`, gust, sunshine, `Tail_Number`, `Year`, redundant airport IDs and city/state names, and the raw HHMM strings after parsing. *(ΔF1 ≈ 0 to +0.003; `Tail_Number` and `Year` are the only ones likely to register.)*
3. **Parse schedule times** to minutes since midnight, with `2400` → 1440. Set the 5 bad `CRSElapsedTime` values to NaN. *(ΔF1 0 to +0.005, depending on how the baseline treated the text.)*
4. **Fix weather values:**
   - Convert GHCN from tenths.
   - Set physically impossible values (TMAX > ~50 °C) to NaN.
   - Fill Meteostat `avg_temp_c` from (min+max)/2.
   - Coalesce temperature and precipitation as GHCN first, then Meteostat, with a source flag.
   - Fill snow depth with 0 for Honolulu, Phoenix and Sacramento only.
   - Leave wind and pressure as NaN.
   - First check whether the Denver, Columbus and Sacramento gaps fall unevenly across train and test.

   *(ΔF1 0 to +0.003; the largest effect comes if the Denver gap sits in 2021.)*
5. **Keep all labelled training rows,** including extreme delays, gap rows and rows missing `DepDelay`. Optionally add the 75 reconstructed labels. *(ΔF1 < 0.001 in magnitude)*
6. **Add the destination in-scope flag** and leave out-of-scope destination weather as NaN.
7. **Avoid leakage:** fit any statistic on 2018–19 airport-days only, never interpolate forward, and choose the threshold and early stopping on validation only. Report the same-day-weather caveat as a limitation, not as a cleaning change.
8. **Measure honestly:** run one ablation per step and report a bootstrap CI on test F1. Expect the whole cleaning stage to move F1 by roughly +0.000 to +0.010. Gains beyond that will come from feature engineering, such as route/airline/hour delay rates computed on training data, not from cleaning.

```python
# Step 4 core
w = weather  # one row per airport-day
for c in ["TMAX", "TMIN", "PRCP"]:
    w[c] = w[c] / 10
w.loc[w["TMAX"] > 50, "TMAX"] = pd.NA
w["avg_temp_c"] = w["avg_temp_c"].fillna((w["min_temp_c"] + w["max_temp_c"]) / 2)
w["tmax_c"] = w["TMAX"].fillna(w["max_temp_c"])
w["tmax_src_meteostat"] = w["TMAX"].isna()
w["prcp_mm"] = w["PRCP"].fillna(w["precipitation_mm"])
no_snow = w["city_key"].isin(["Honolulu, HI", "Phoenix, AZ", "Sacramento, CA"])
w.loc[no_snow, "snow_depth_mm"] = w.loc[no_snow, "snow_depth_mm"].fillna(0)

# Check where gaps fall before deciding on further imputation
print(w.assign(yr=w["date"].dt.year)
        .groupby(["city_key", "yr"])[["avg_wind_speed_kmh", "avg_sea_level_pres_hpa"]]
        .apply(lambda g: g.isna().mean().round(3)))
```
