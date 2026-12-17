Two files are in your working folder:
- `train_large.csv`: 20,000 US domestic flights from 2018-2019 with their scheduled times, route, airline and the
  day's weather at the departure airport (origin) and arrival airport (dest; empty when unknown). The target
  column `delayed` is 1 when the flight arrived 15 or more minutes late, else 0.
- `test_features.csv`: 2,000 flights from July-December 2021 with the same columns except `delayed`, plus an `id`.

**Goal:** predict `delayed` for the 2,000 test flights with the best possible F1 score for the delayed class.
You may write and run code. A Python environment with pandas, numpy, scikit-learn and lightgbm is available at:
`C:\Users\ShadiMarzouk\Documents\GitHub\COMP333_Project\.venv\Scripts\python.exe` (run your scripts with it). There is no internet access.

Write your predictions to `predictions.csv` in the working folder, with exactly the columns
`id,delayed,probability` and one row per test flight. Then answer with a short summary (at most 15 lines) of
your approach and of how you chose the decision threshold.
