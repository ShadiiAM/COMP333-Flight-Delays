I am a university student building a data science pipeline for a course project. Integration, cleaning and transformation are done. I need your help with the **feature selection** stage.

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)? Inputs may only use information known before departure: schedule, airline, route, and the day's weather at the origin airport and (when available) the destination airport.

**How every change is measured.**
- Time split: train on 2018-2019, validation = Jan-Jun 2021, test = Jul-Dec 2021. The validation and test flights and their labels are fixed for every experiment. 2020 (COVID-19) is not used for training.
- Model: LightGBM, fixed hyperparameters (255 leaves, min 1000 rows per leaf, learning rate 0.08, feature/bagging fraction 0.8), native handling of missing values and of categorical columns, early stopping on validation, threshold chosen on validation to maximise F1.
- Main metric: F1 of the "delayed" class on the test set. Decisions must be made on validation, not on test.

**Measured so far.**

| Stage | Features | Validation F1 | Test F1 |
|---|---|---|---|
| Baseline (raw) | 72 | 0.3328 | 0.3539 |
| After cleaning | 60 | 0.3317 | 0.3567 |
| After the core transformations (times parsed, cyclic hour/month, weekend, temperature range) | 69 | 0.3360 | 0.3618 |
| A hand-picked 30-feature list (airline, airports, calendar, hour, distance, duration, origin/destination weather) | 30 | 0.3354 | 0.3601 |

The full candidate list (82 columns after all proposed transformations; types, cardinality, nulls) is in the data context below.

**Functional dependencies found earlier in this project (exact in the data):**
- `Origin` determines `OriginAirportID`, `OriginAirportSeqID`, `OriginCityMarketID`, `OriginCityName`, `OriginState`, `OriginStateFips`, `OriginStateName`, `OriginWac`; the same holds for `Dest`.
- `Marketing_Airline_Network` = `IATA_Code_Marketing_Airline` and determines `DOT_ID_Marketing_Airline`; the same holds for the operating airline.
- `Month` determines `Quarter`; `CRSDepTime` determines `DepTimeBlk`; `CRSArrTime` determines `ArrTimeBlk`; `Distance` determines `DistanceGroup`.
- `Year` takes only the values 2018 and 2019 in training, and only 2021 in validation and test.

**Please answer:**
1. Which feature-selection method(s) would you use here, and why? Consider filter, embedded and wrapper methods, the cost of retraining (each fit takes about 3 minutes), and the risk of overfitting the selection to the validation set.
2. Go through the candidate columns: which would you drop, and why (redundant by an FD, does not transfer to 2021, too high cardinality, leakage risk, near-constant, ...)? Which must be kept?
3. Propose a concrete final feature list. If you propose alternatives, rank them in the order you would test them.
4. How should the selection be validated so that the test set stays untouched, and how would you check that the selected features are stable over time (2018-2019 vs 2021)?
5. Predict the test F1 of your proposed list compared with the 69-feature and 30-feature results above.

Answer in Markdown, with pandas/LightGBM snippets where they help. Be concrete and say when you are unsure.

---

{{CONTEXT}}
