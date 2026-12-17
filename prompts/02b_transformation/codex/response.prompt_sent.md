I am a university student building a data science pipeline for a course project. Integration and cleaning are done. I need your help with the **data transformation** stage (encodings, parsing, derived features). Feature *selection* comes afterwards as a separate stage, so please do not remove columns here unless a transformation replaces them.

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)? Inputs may only use information known before departure: schedule, airline, route, and the day's weather at the origin airport and (when the destination is one of the 18 scoped airports) the destination airport.

**How every change is measured.**
- Time split: train on 2018-2019, validation = Jan-Jun 2021, test = Jul-Dec 2021. The validation and test flights and their labels are fixed for every experiment.
- Model: LightGBM (gradient-boosted trees), fixed hyperparameters, native handling of missing values and of pandas categorical columns, early stopping on validation, threshold chosen on validation to maximise F1.
- Main metric: F1 of the "delayed" class on the test set.
- Scores so far: baseline (raw integrated data) test F1 = 0.3539; after cleaning = 0.3567.

The cleaned columns (types, cardinality, nulls, examples) are listed in the data context below. Note that `CRSDepTime`/`CRSArrTime` are still 'HHMM' text and that text columns are passed to LightGBM as categoricals.

**Please answer:**
1. Which transformations do you recommend, in priority order? For each: the exact transformation, the columns it applies to, and why it should help *a gradient-boosted tree* in particular (many transformations that help linear models do nothing for trees).
2. How should the high-cardinality categorical columns (`Tail_Number`, flight numbers, airports, routes) be encoded for LightGBM? Native categorical, frequency/target encoding, or something else? How would you avoid leakage and overfitting?
3. Which derived features would you add from the existing columns only, with no new data sources: calendar (holidays, ...), schedule (hour, congestion), route, weather (thresholds, interactions, ...)? Mark which ones need statistics *learned from the training data*, and say how to compute them without leaking validation/test information.
4. How should the time columns be represented, and what about flights that cross midnight or time zones?
5. Is there anything in the current representation that hides useful information from the model, or that will not transfer from 2018-2019 to 2021?
6. For each transformation, predict whether test F1 will go up, down or stay the same, and roughly by how much.

Answer in Markdown, with pandas snippets where they help. Be concrete and say when you are unsure.

---

# Data context for the transformation and feature-selection stages

Produced by `scripts/prompt_context.py`-style profiling of the **cleaned** modelling table (training rows 2018-2019, 3545263 rows). `origin_*` = weather at the departure airport, `dest_*` = at the destination (NaN when the destination is not one of the 18 scoped airports, 81.3% of training rows).

Delay rate in training: 18.2%; validation (Jan-Jun 2021): 13.6%; test (Jul-Dec 2021): 19.4%.

## Columns available after cleaning (60)

| column | dtype | distinct_in_train | null_pct | examples |
|---|---|---|---|---|
| Year | int64 | 2 | 0.0 | 2018, 2019 |
| Quarter | int64 | 4 | 0.0 | 1, 2, 3, 4 |
| Month | int64 | 12 | 0.0 | 1, 2, 3, 4 |
| DayofMonth | int64 | 31 | 0.0 | 1, 2, 3, 4 |
| DayOfWeek | int64 | 7 | 0.0 | 1, 2, 3, 4 |
| Marketing_Airline_Network | category | 11 | 0.0 | AA, AS, B6, DL |
| Operated_or_Branded_Code_Share_Partners | category | 16 | 0.0 | AA, AA_CODESHARE, AS, B6 |
| DOT_ID_Marketing_Airline | int64 | 11 | 0.0 | 19805, 19930, 20409, 19790 |
| IATA_Code_Marketing_Airline | category | 11 | 0.0 | AA, AS, B6, DL |
| Flight_Number_Marketing_Airline | int64 | 7031 | 0.0 | 139, 495, 607, 610 |
| Operating_Airline | category | 26 | 0.0 | AA, OO, YX, OH |
| DOT_ID_Operating_Airline | int64 | 26 | 0.0 | 19805, 20304, 20452, 20397 |
| IATA_Code_Operating_Airline | category | 26 | 0.0 | AA, OO, YX, OH |
| Tail_Number | category | 6380 | 0.0 | N9015D, N814AW, N604AW, N679AW |
| Flight_Number_Operating_Airline | int64 | 7044 | 0.0 | 139, 495, 607, 610 |
| OriginAirportID | int64 | 18 | 0.0 | 10397, 10423, 10466, 10529 |
| OriginAirportSeqID | int64 | 18 | 0.0 | 1039707, 1042302, 1046602, 1052906 |
| OriginCityMarketID | int64 | 15 | 0.0 | 30397, 30423, 30466, 30529 |
| Origin | category | 18 | 0.0 | ATL, AUS, AZA, BDL |
| OriginCityName | category | 15 | 0.0 | Atlanta, GA, Austin, TX, Phoenix, AZ, Hartford, CT |
| OriginState | category | 14 | 0.0 | GA, TX, AZ, CT |
| OriginStateFips | category | 14 | 0.0 | 13, 48, 04, 09 |
| OriginStateName | category | 14 | 0.0 | Georgia, Texas, Arizona, Connecticut |
| OriginWac | int64 | 14 | 0.0 | 34, 74, 81, 11 |
| DestAirportID | int64 | 276 | 0.0 | 13303, 14107, 11298, 11057 |
| DestAirportSeqID | int64 | 302 | 0.0 | 1330303, 1410702, 1129806, 1105703 |
| DestCityMarketID | int64 | 251 | 0.0 | 32467, 30466, 30194, 31057 |
| Dest | category | 276 | 0.0 | MIA, PHX, DFW, CLT |
| DestCityName | category | 268 | 0.0 | Miami, FL, Phoenix, AZ, Dallas/Fort Worth, TX, Charlotte, NC |
| DestState | category | 52 | 0.0 | FL, AZ, TX, NC |
| DestStateFips | category | 52 | 0.0 | 12, 04, 48, 37 |
| DestStateName | category | 52 | 0.0 | Florida, Arizona, Texas, North Carolina |
| DestWac | int64 | 52 | 0.0 | 33, 81, 74, 36 |
| CRSDepTime | category | 1252 | 0.0 | 0735, 1137, 1730, 1559 |
| DepTimeBlk | category | 19 | 0.0 | 0700-0759, 1100-1159, 1700-1759, 1500-1559 |
| CRSArrTime | category | 1400 | 0.0 | 0932, 1354, 1905, 1735 |
| ArrTimeBlk | category | 19 | 0.0 | 0900-0959, 1300-1359, 1900-1959, 1700-1759 |
| CRSElapsedTime | float64 | 557 | 0.0 | 117.0, 257.0, 155.0, 156.0 |
| Distance | float64 | 870 | 0.0 | 594.0, 1587.0, 731.0, 226.0 |
| DistanceGroup | int64 | 11 | 0.0 | 3, 7, 1, 8 |
| origin_tmax_c | float64 | 113 | 0.0 | -1.6, 0.0, 22.8, -11.0 |
| origin_tmin_c | float64 | 107 | 0.0 | -7.7, -4.3, 6.1, -20.5 |
| origin_tavg_c | float64 | 626 | 0.0 | -4.1, -2.3, 13.4, -15.7 |
| origin_prcp_mm | float64 | 240 | 0.0 | 0.0, 1.0, 5.3, 17.3 |
| origin_snow_depth_mm | float64 | 21 | 0.0 | 0.0, 80.0, 50.0, 30.0 |
| origin_wind_speed_kmh | float64 | 212 | 0.0 | 21.2, 12.2, 5.4, 11.5 |
| origin_wind_dir_deg | float64 | 360 | 17.87 | 330.0, 309.0, 353.0, 294.0 |
| origin_pressure_hpa | float64 | 425 | 0.0 | 1031.5, 1040.1, 1019.3, 1026.1 |
| origin_season | category | 4 | 0.0 | Winter, Spring, Summer, Autumn |
| origin_snow_unknown | bool | 2 | 0.0 | False, True |
| dest_tmax_c | float64 | 113 | 81.33 | 22.8, -3.2, -10.5, 6.7 |
| dest_tmin_c | float64 | 107 | 81.33 | 6.1, -10.5, -17.7, -4.9 |
| dest_tavg_c | float64 | 626 | 81.33 | 13.4, -7.4, -14.7, -0.4 |
| dest_prcp_mm | float64 | 240 | 81.33 | 0.0, 1.0, 5.3, 2.5 |
| dest_snow_depth_mm | float64 | 21 | 81.33 | 0.0, 50.0, 80.0, 30.0 |
| dest_wind_speed_kmh | float64 | 212 | 81.33 | 5.4, 18.7, 26.3, 5.0 |
| dest_wind_dir_deg | float64 | 360 | 84.87 | 318.0, 294.0, 309.0, 285.0 |
| dest_pressure_hpa | float64 | 425 | 81.33 | 1019.3, 1032.4, 1023.6, 1028.6 |
| dest_season | category | 4 | 81.33 | Winter, Spring, Summer, Autumn |
| dest_snow_unknown | object | 2 | 81.33 | False, True |
