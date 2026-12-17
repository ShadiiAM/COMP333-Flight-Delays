# Data context for the cleaning stage

Produced by `scripts/prompt_context.py` from the integrated raw data (flights joined to weather; nothing cleaned). Scope: 6,246,813 BTS flights departing 18 airports, 2018-2021; weather for those 18 airports, 26,298 airport-days (18 x 1,461).

## Flights: target and status

| status | flights | with_ArrDel15 | with_ArrDelay | with_DepDelay | with_ActualElapsedTime |
|---|---|---|---|---|---|
| completed | 6098267 | 6098186 | 6098186 | 6098141 | 6098266 |
| cancelled | 134235 | 0 | 0 | 2727 | 0 |
| diverted | 14311 | 0 | 0 | 14310 | 0 |

## Flights: nulls in the pre-departure columns (only columns with nulls shown)

| col | nulls |
|---|---|
| Tail_Number | 50233 |
| CRSElapsedTime | 2 |
| CRSDepTime | 0 |
| Distance | 0 |

## Flights: time arithmetic

For a completed flight the columns should satisfy `ArrDelay - DepDelay = ActualElapsedTime - CRSElapsedTime` (gap = 0).

| check_ | n |
|---|---|
| completed flights | 6098267 |
| ArrDelay NULL but DepDelay, ActualElapsedTime, CRSElapsedTime present | 75 |
| ArrDelay and DepDelay both NULL | 5 |
| gap = 0 | 6097881 |
| \|gap\| = 1440 exactly (one day) | 6 |
| other non-zero gap | 178 |
| CRSElapsedTime <= 0 or NULL (all flights) | 5 |

## Flights: arrival delay distribution (completed flights, minutes)

| min | p01 | median | p99 | max | over_24h | under_minus_2h |
|---|---|---|---|---|---|---|
| -233.0 | -36.0 | -7.0 | 171.0 | 2965.0 | 108 | 3 |

## Weather, GHCN-Daily at each airport's matched station (values as stored: tenths of degC / mm)

| airport_days | tmax_null_pct | tmin_null_pct | prcp_null_pct | evap_null_pct | tmax_min | tmax_max | tmin_min | prcp_max |
|---|---|---|---|---|---|---|---|---|
| 26298 | 0.01 | 0.02 | 0.06 | 100.0 | -171 | 539 | -266 | 2012 |

## Weather, Meteostat city station: null % per city (2018-2021)

| city_key | days | avg_temp | max_temp | precip | snow_depth | wind_speed | pressure | gust | sunshine |
|---|---|---|---|---|---|---|---|---|---|
| Atlanta, GA | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 100.0 | 100.0 |
| Austin, TX | 1461 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 4.7 | 100.0 | 100.0 |
| Boise, ID | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 100.0 | 100.0 |
| Boston, MA | 1461 | 0.0 | 0.0 | 0.0 | 99.3 | 0.0 | 1.8 | 100.0 | 100.0 |
| Columbus, OH | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 | 100.0 | 100.0 |
| Denver, CO | 1461 | 14.0 | 0.0 | 0.0 | 0.0 | 14.0 | 14.0 | 100.0 | 100.0 |
| Hartford, CT | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.8 | 100.0 | 100.0 |
| Honolulu, HI | 1461 | 0.0 | 0.0 | 0.0 | 99.9 | 0.0 | 1.2 | 100.0 | 100.0 |
| Indianapolis, IN | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 100.0 | 100.0 |
| Nashville, TN | 1461 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 2.5 | 100.0 | 99.1 |
| Phoenix, AZ | 1461 | 0.0 | 0.0 | 0.0 | 7.3 | 0.0 | 0.3 | 100.0 | 100.0 |
| Richmond, VA | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.4 | 100.0 | 99.9 |
| Sacramento, CA | 1461 | 0.0 | 0.0 | 0.0 | 16.9 | 0.0 | 15.0 | 100.0 | 100.0 |
| Salt Lake City, UT | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 100.0 | 100.0 |
| Washington, DC | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 | 100.0 | 100.0 |

## Weather, Meteostat value ranges (15 scoped cities)

| min_temp_min | max_temp_max | precip_max | snow_depth_max | wind_max | pres_min | pres_max |
|---|---|---|---|---|---|---|
| -24.3 | 47.8 | 201.2 | 360.0 | 61.2 | 983.9 | 1043.4 |

## Weather, the two sources on the same airport-day (GHCN converted to degC / mm)

| airport_days | tmax_missing_in_both | prcp_missing_in_both | tmax_differs_over_5c | prcp_differs_over_10mm | mean_abs_tmax_diff_c |
|---|---|---|---|---|---|
| 26298 | 0 | 1 | 384 | 196 | 0.35 |
