I wrote `predictions.csv` with 2,000 rows and the columns `id,delayed,probability`. On held-out data the model scored an F1 of about 0.40 for the delayed class, with an AUC of about 0.71.

**Approach**
- **Features:** month, day of year, day of month and weekday; scheduled departure and arrival as fractional hours; an overnight flag; scheduled minutes, distance and their ratio (speed). I used all the weather columns, plus combined origin+destination rain and snow and the origin's daily temperature range. Airline, origin and destination are categorical features with smoothing.
- **Dropped:** the year, so the model doesn't learn a 2018-to-2019 trend it would wrongly carry into 2021. Also `dest_wind_kmh`, which is about 80% empty, and the route, which made the model overfit.
- **Model:** LightGBM with strong regularisation. The final prediction is the average of 5 models trained on all 20,000 flights with different random seeds.
- **Validation:** I held out Jul–Dec 2019 to mimic the test period, which is later in time and the same months of the year. I also ran a 5-fold cross-validation on all the training data as a check.

**Decision threshold**
- On the held-out Jul–Dec 2019 data I tried thresholds from 0.05 to 0.60. F1 peaked at **0.20** (F1 0.400). The cross-validation peak was **0.22** (F1 0.409).
- I used the average, **0.21**. F1 changes little around this point, and it is well below 0.5, as you'd expect when only about 18% of flights are delayed.
- At 0.21, 24.5% of test flights are flagged as delayed. Their average predicted probability is 0.16, in line with the training delay rate.
- **Risk:** the test flights come from 2021, after the pandemic, and their real delay rate may differ from 2018–2019. If it does, the best threshold would move, and I had no 2021 labels to check it against.
