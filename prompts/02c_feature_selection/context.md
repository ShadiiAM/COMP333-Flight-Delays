# Data context for the feature-selection stage

Produced by `scripts/prompt_context.py`-style profiling of the **cleaned and transformed** modelling table (training rows 2018-2019, 3545263 rows). `origin_*` = weather at the departure airport, `dest_*` = at the destination (NaN when the destination is not one of the 18 scoped airports, 81.3% of training rows).

Delay rate in training: 18.2%; validation (Jan-Jun 2021): 13.6%; test (Jul-Dec 2021): 19.4%.

## Candidate columns after cleaning and transformation (82)

| column | dtype | distinct_in_train | null_pct | examples |
|---|---|---|---|---|
| year | int64 | 2 | 0.0 | 2018, 2019 |
| Quarter | int64 | 4 | 0.0 | 1, 2, 3, 4 |
| month | int64 | 12 | 0.0 | 1, 2, 3, 4 |
| day_of_month | int64 | 31 | 0.0 | 1, 2, 3, 4 |
| day_of_week | int64 | 7 | 0.0 | 1, 2, 3, 4 |
| airline_code | category | 11 | 0.0 | AA, AS, B6, DL |
| Operated_or_Branded_Code_Share_Partners | category | 16 | 0.0 | AA, AA_CODESHARE, AS, B6 |
| DOT_ID_Marketing_Airline | category | 11 | 0.0 | 19805, 19930, 20409, 19790 |
| IATA_Code_Marketing_Airline | category | 11 | 0.0 | AA, AS, B6, DL |
| Flight_Number_Marketing_Airline | int64 | 7031 | 0.0 | 139, 495, 607, 610 |
| Operating_Airline | category | 26 | 0.0 | AA, OO, YX, OH |
| DOT_ID_Operating_Airline | category | 26 | 0.0 | 19805, 20304, 20452, 20397 |
| IATA_Code_Operating_Airline | category | 26 | 0.0 | AA, OO, YX, OH |
| Tail_Number | category | 6380 | 0.0 | N9015D, N814AW, N604AW, N679AW |
| Flight_Number_Operating_Airline | int64 | 7044 | 0.0 | 139, 495, 607, 610 |
| OriginAirportID | category | 18 | 0.0 | 10397, 10423, 10466, 10529 |
| OriginAirportSeqID | category | 18 | 0.0 | 1039707, 1042302, 1046602, 1052906 |
| OriginCityMarketID | category | 15 | 0.0 | 30397, 30423, 30466, 30529 |
| origin_airport | category | 18 | 0.0 | ATL, AUS, AZA, BDL |
| OriginCityName | category | 15 | 0.0 | Atlanta, GA, Austin, TX, Phoenix, AZ, Hartford, CT |
| OriginState | category | 14 | 0.0 | GA, TX, AZ, CT |
| OriginStateFips | category | 14 | 0.0 | 13, 48, 04, 09 |
| OriginStateName | category | 14 | 0.0 | Georgia, Texas, Arizona, Connecticut |
| OriginWac | category | 14 | 0.0 | 34, 74, 81, 11 |
| DestAirportID | category | 276 | 0.0 | 13303, 14107, 11298, 11057 |
| DestAirportSeqID | category | 302 | 0.0 | 1330303, 1410702, 1129806, 1105703 |
| DestCityMarketID | category | 251 | 0.0 | 32467, 30466, 30194, 31057 |
| dest_airport | category | 276 | 0.0 | MIA, PHX, DFW, CLT |
| DestCityName | category | 268 | 0.0 | Miami, FL, Phoenix, AZ, Dallas/Fort Worth, TX, Charlotte, NC |
| DestState | category | 52 | 0.0 | FL, AZ, TX, NC |
| DestStateFips | category | 52 | 0.0 | 12, 04, 48, 37 |
| DestStateName | category | 52 | 0.0 | Florida, Arizona, Texas, North Carolina |
| DestWac | category | 52 | 0.0 | 33, 81, 74, 36 |
| DepTimeBlk | category | 19 | 0.0 | 0700-0759, 1100-1159, 1700-1759, 1500-1559 |
| ArrTimeBlk | category | 19 | 0.0 | 0900-0959, 1300-1359, 1900-1959, 1700-1759 |
| crs_elapsed_min | float64 | 557 | 0.0 | 117.0, 257.0, 155.0, 156.0 |
| distance_mi | float64 | 870 | 0.0 | 594.0, 1587.0, 731.0, 226.0 |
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
| origin_snow_unknown | int8 | 2 | 0.0 | 0, 1 |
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
| origin_day_departures | int64 | 1037 | 0.0 | 810, 157, 16, 83 |
| origin_hour_departures | int64 | 106 | 0.0 | 13, 44, 49, 73 |
| dest_day_arrivals_from_scope | int64 | 216 | 0.0 | 59, 87, 124, 106 |
| crs_dep_min | int64 | 1252 | 0.0 | 455, 697, 1050, 959 |
| crs_arr_min | int64 | 1400 | 0.0 | 572, 834, 1145, 1055 |
| route | category | 1241 | 0.0 | ATL-MIA, ATL-PHX, ATL-DFW, ATL-CLT |
| days_to_holiday | int64 | 98 | 0.0 | 0, -1, -2, -3 |
| day_of_year | int32 | 365 | 0.0 | 1, 2, 3, 4 |
| origin_freezing_precip | int8 | 2 | 0.0 | 0, 1 |
| dest_freezing_precip | int8 | 2 | 0.0 | 0, 1 |
| max_prcp_mm | float64 | 240 | 0.0 | 0.0, 1.0, 5.3, 2.5 |
| max_snow_depth_mm | float64 | 21 | 0.0 | 0.0, 50.0, 80.0, 30.0 |
| origin_tmax_anomaly_c | float64 | 5584 | 0.0 | -13.107796705199453, -16.44746901911363, 1.6306214689265524, -12.546645299145299 |
| crs_dep_hour | int64 | 24 | 0.0 | 7, 11, 17, 15 |
| crs_dep_minute | int64 | 60 | 0.0 | 35, 37, 30, 59 |
| crs_arr_hour | int64 | 24 | 0.0 | 9, 13, 19, 17 |
| crs_arr_minute | int64 | 60 | 0.0 | 32, 54, 5, 35 |
| dep_hour_sin | float64 | 21 | 0.0 | 0.9659258262890683, 0.258819045102521, -0.9659258262890683, -0.7071067811865471 |
| dep_hour_cos | float64 | 22 | 0.0 | -0.25881904510252063, -0.9659258262890682, -0.7071067811865479, 0.2588190451025203 |
| month_sin | float64 | 11 | 0.0 | 0.0, 0.49999999999999994, 0.8660254037844386, 1.0 |
| month_cos | float64 | 11 | 0.0 | 1.0, 0.8660254037844387, 0.5000000000000001, 6.123233995736766e-17 |
| is_weekend | int8 | 2 | 0.0 | 0, 1 |
| origin_temp_range_c | float64 | 346 | 0.0 | 6.1, 4.3, 16.700000000000003, 9.5 |
| dest_in_scope | int8 | 2 | 0.0 | 0, 1 |
