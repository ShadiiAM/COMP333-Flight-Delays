Created [predictions.csv](predictions.csv) with all 2,000 flights and exactly `id,delayed,probability`.

- Blended regularized LightGBM models with spline logistic regression, then refit on all training flights.
- Used schedule, route, airline, seasonal, and weather features.
- Chose threshold **0.185** by maximizing smoothed average F1 across two time-based validation splits.
- Validation F1: **0.403** for 2019 and **0.390** for July–December 2019.
- Predicted **617** delayed flights; verified IDs, columns, and probability bounds.
