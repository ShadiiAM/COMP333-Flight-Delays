# Review of the other assistant's answer

Overall this is a strong answer. The source choices are sound, it is honest about what it could not verify, and it raises the most important design issue: same-day observed weather leaks information. Its main weaknesses are three omissions. It names no concrete source that would fix the leakage problem it raises. It overlooks official BTS airport coordinates and the NOAA airport-specific products. It says little about modeling pitfalls such as COVID-era shift and class imbalance.

I have not live-checked any URLs or Kaggle inventories either. My notes below come from my own knowledge, and I flag where I'm unsure.

---

## 1. Correct and important recommendations

| Recommendation | Why it matters |
|---|---|
| **BTS *Reporting Carrier On-Time Performance* as the flight source** | This is the official source of the 15-minute definition. `ArrDel15`, `ArrDelay` and `ArrDelayMinutes` are native fields. The PREZIP monthly URL pattern it gives matches the TranStats layout I know. |
| **Same-day observed weather is leakage** | This is the single most important point. A daily precipitation or wind summary includes hours after departure. Late-day storms are exactly what cause delays, so this leak will inflate measured performance. |
| **Not a census of all flights** | Correct. Only carriers above a revenue-share threshold (about 0.5% of domestic scheduled passenger revenue) must report. Regional carriers flying under a mainline brand appear under their own operating codes. |
| **Don't mix Reporting- and Marketing-carrier products** | Correct. The Marketing Carrier table started in 2018, and combining it with the reporting product risks double-counting codeshare flights. |
| **Canceled and diverted flights have no arrival-delay target** | Correct. `ArrDel15` is null for them, so coding them as 0 would be a real bug. Documenting the exclusion is the right move. |
| **Local times, overnight flights, DST** | Correct. `CRSDepTime` and `CRSArrTime` are local `hhmm` values, and some files contain `2400`. |
| **GSOD pitfalls** | All valid: snow depth (`SNDP`) is not snowfall, missing values use sentinels (`9999.9`, `999.9`, `99.99`), units are imperial or mb, and a station ID (USAF-WBAN) is not an airport code. |
| **Explicit leakage list** | Exclude actual times, `DepDelay`/`DepDel15`, taxi and wheels times, and the delay-cause fields (`CarrierDelay`, `WeatherDelay`, and so on). |
| **Join hygiene** | Check that joins don't multiply rows, measure unmatched records by flight count as well as by ID, and treat unmatched IDs as issues to resolve rather than rows to drop silently. |
| **DuckDB, column selection, monthly conversion to Parquet** | This is the right workflow for a laptop. |
| **Rejecting the Kaggle `usdot/flight-delays` dataset** | Correct. It covers 2015 only. |

## 2. Wrong, risky or unsupported claims

1. **It treats the weather timing as a "conflict" but leaves no practical way out.** The student asked for weather *on the day of the flight*. Calling that infeasible is right. But the answer only offers "cutoff-available observations or archived forecasts" and names no dataset for either. A student following it would be stuck. Concrete fixes appear in section 3.

2. **"Daily summaries generally use UTC-day reporting" for GSOD is plausible but unverified.** GSOD's own documentation notes that max/min temperature and precipitation report times vary by region. Precipitation is assembled from synoptic reports, and a flag (A–I) shows how complete the period is. I would not rely on a single day definition without reading the GSOD readme. The answer hedges with "generally" but should have said to verify this.

3. **Choosing GSOD first is defensible, but it ignores a better fit for US airports.** NOAA *Local Climatological Data* (LCD) daily summaries are keyed to airport WBAN stations. They use a local-standard-time day and include snowfall (`DailySnowfall`, where observed), sea-level pressure, wind, and weather-type codes. That matches the student's wish list ("snow") better than GSOD, which has no snowfall field.

4. **The GHCN-Daily assessment is slightly off for airports.** Major airports are first-order ASOS stations, so wind (`AWND`, `WSF2`) and weather-type flags (`WT**`) are usually present there. However, ASOS does not measure snowfall automatically, so `SNOW` at airports depends on human augmentation and is patchy. The answer's claim that GHCN-D is "attractive for snowfall" is therefore weaker for airports than it implies.

5. **OurAirports as the primary coordinate source is acceptable but not the best choice.** BTS publishes an official *Master Coordinate* table in its Aviation Support Tables. It is keyed by the same `AIRPORT_ID` used in the flight data, includes lat/lon, and has validity dates. That removes the "current snapshot, not historical" problem the answer itself flags.

6. **The Kaggle row is uncertain.** The `robikscube/flight-delay-dataset-20182022` slug and the author attribution match my memory, but I'm unsure of the displayed title (it may be *Flight Status Prediction*). I recall the "combined" files keep only a subset of columns, and 2022 is a partial year. The answer's advice to verify before use is correct either way.

## 3. Important omissions

**Weather and linkage**

- **GSOD's `FRSHTT` field.** It holds daily binary flags for fog, rain, snow, hail, thunder and tornado. Visibility (`VISIB`) and gusts (`GUST`) are also available. These are among the most predictive delay features, and the answer doesn't mention them.
- **The easy airport-to-station crosswalk.** NOAA's `isd-history.csv` has an `ICAO` column, such as `KORD`. You can go from the BTS airport code to the ICAO code via OurAirports `ident`/`gps_code` and then match directly to the station. Distance matching should only be a fallback.
- **A source for strict pre-departure weather.**
  - The **Iowa Environmental Mesonet (IEM) ASOS/METAR archive** is free, keyed by airport identifier, and hourly. You can compute "weather in the N hours before scheduled departure," which removes the leakage problem.
  - NOAA **ISD/LCD hourly** data works the same way.
  - Archived TAF forecasts exist (IEM has some, and NOAA NCEI has others), but I'm unsure of their coverage back to 2018.
- **A pragmatic course-project option.** You can use same-day observed weather while stating explicitly that it is a "perfect forecast" upper bound. Comparing that against previous-day or pre-departure hourly weather would make a good result for the report.

**Flights and time zones**

- **A concrete time-zone source.** Neither BTS nor OurAirports provides IANA time zones for flight timestamps. Options are deriving them from coordinates (for example with `timezonefinder`) or the older OpenFlights `airports.dat`.
- **Scope filtering.** BTS "domestic" includes Puerto Rico, the US Virgin Islands, Guam and other territories. Decide whether to keep them, and check that weather coverage exists there.
- **Carrier churn in 2018–2021.** Virgin America was absorbed into Alaska Airlines in 2018, regional carriers changed affiliations, and the set of reporting carriers shifts. Airline-level features therefore aren't stationary.

**Modeling**

- **Class imbalance.** Roughly 18–20% of flights were delayed 15+ minutes in 2018–19, and the rate was much lower in 2020. Use PR-AUC or F1 alongside accuracy.
- **Distribution shift and the split strategy.** COVID changed traffic volumes and delay rates drastically. A random split leaks seasonal and day-level patterns. Use a time-based split, such as training on 2018–19 and testing on 2021, and discuss how 2020 is handled.
- **Same-day correlation.** Flights on the same day and airport share weather and congestion. Random row-level splits therefore overstate performance even without explicit leakage.
- **Scale.** Expect roughly 25–28M rows over four years. That is fine with DuckDB and Parquet, but it confirms the advice to avoid loading full-width CSVs into pandas.

## 4. Merged final recommendation

1. **Flights:** BTS *Reporting Carrier On-Time Performance*, 48 monthly PREZIP files for 2018–2021, converted to Parquet with DuckDB.
   - Target: `ArrDel15` on non-canceled, non-diverted flights.
   - Exclude all post-departure fields.
2. **Airports:** the BTS *Master Coordinate* table, keyed by `AIRPORT_ID`, as primary. OurAirports `airports.csv` for the ICAO codes and as a cross-check. Derive IANA time zones from the coordinates.
3. **Airlines:** BTS lookups `L_UNIQUE_CARRIERS` (joined to `Reporting_Airline`) and `L_AIRLINE_ID` (joined to `DOT_ID_Reporting_Airline`).
4. **Weather (daily):**
   - NOAA **GSOD**: temperature, precipitation, wind, pressure, visibility, plus the `FRSHTT` flags.
   - Optionally NOAA **LCD** daily for snowfall.
   - Link to airports through the `isd-history.csv` ICAO field, and check station distance and coverage.
5. **Weather (leakage-safe):**
   - Ideally, hourly METAR data from the IEM ASOS archive aggregated over the hours before scheduled departure.
   - Otherwise, previous-day weather.
   - If you keep same-day weather, label it as a "perfect forecast" upper bound in the report.
6. **Validation:** use a time-based train/test split with imbalance-aware metrics. Run the post-download checks the answer lists (48-month inventory, `ArrDel15` consistency, duplicates, join coverage), plus per-variable weather missingness by station.
