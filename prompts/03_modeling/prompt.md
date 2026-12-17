I am a university student building a data science pipeline for a course project. Data preparation is done. I need your help with the **modelling** stage.

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)? Inputs use only information known before departure.

**Data (prepared table).**
- 3,545,263 training flights (2018-2019, 18.2 % delayed); validation = 635,323 flights (Jan-Jun 2021, 13.6 % delayed); test = 821,188 flights (Jul-Dec 2021, 19.4 % delayed). 2020 (COVID-19, 9.4 % delayed, 1.1 M flights) is available as an extra stress test but is not used for training.
- About 30-40 features:
  - categorical: marketing airline (11 levels), origin airport (18), destination airport (~300), optionally route (~800);
  - calendar: month, day of week, weekend, day of year, days to the nearest holiday;
  - schedule: departure hour (also sin/cos), minutes since midnight, scheduled duration, distance, scheduled departures per origin per day/hour;
  - weather at origin and destination: max/min/avg temperature, temperature range, precipitation, snow depth, wind speed, pressure, a few flags. Destination weather is missing for some flights.
- All columns are numeric or pandas categorical, with missing values present.

**Current model.** LightGBM with fixed hyperparameters: learning rate 0.08, 255 leaves, min 1000 rows per leaf, feature and bagging fraction 0.8, L2 = 1, early stopping on validation AUC. Decision threshold chosen on validation to maximise F1 (about 0.23). Test F1 of the delayed class is about 0.36-0.37, test ROC-AUC about 0.67-0.68. One fit takes about 3 minutes on a laptop.

**Main metric:** F1 of the delayed class on the test set. All model choices must be made on validation.

**Please answer:**
1. Which model families would you compare (and which simple baselines), and what would you expect from each on this problem?
2. How should the class imbalance be handled for F1: class weights, resampling (SMOTE, undersampling), threshold tuning, or a combination? What is the risk of each here?
3. How would you tune hyperparameters within a laptop budget (roughly 10-15 fits), and which hyperparameters matter most for LightGBM here?
4. The validation period (13.6 % delayed) and the test period (19.4 %) have different delay rates. How does that affect threshold selection and F1, and what would you do about it?
5. How should the split be done? Would a random split or cross-validation over all years be acceptable? Why or why not?
6. What else would you report besides F1 (calibration, PR-AUC, per-airport results, the 2020 stress test, ...)?
7. Predict the test F1 you would expect to reach, and which single change is most likely to improve it.

Answer in Markdown, with code snippets where they help. Be concrete and say when you are unsure.
