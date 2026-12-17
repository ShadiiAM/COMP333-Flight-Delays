# Improvement over the baseline

Main metric: **F1 of the delayed class** (binary) on the fixed test set (Jul-Dec 2021, 821,188 flights). Each step is cumulative and fully retrained with the same LightGBM settings; the baseline is the integrated raw data (pre-departure columns only) before any preparation. Baseline ROC-AUC: 0.6748. CI: paired Poisson bootstrap (300 resamples) of the test flights.

## 1. Threshold tuned on validation (used during the stages)

| Data preparation step | Baseline score | New score | Delta (New - Baseline) | 95% CI of delta | ROC-AUC |
|---|---|---|---|---|---|
| Cleaning | 0.3647 | 0.3681 | +0.0034 | [+0.0025, +0.0045] | 0.6735 |
| Transformation | 0.3647 | 0.3672 | +0.0025 | [+0.0013, +0.0039] | 0.6782 |
| Feature selection | 0.3647 | 0.3711 | +0.0064 | [+0.0049, +0.0079] | 0.6855 |

## 2. Final threshold rule (decision D03-1), applied to every row

The threshold is tuned on validation reweighted to the 2018-2019 delay rate (18.2%). The last row is the **final model**.

| Data preparation step | Baseline score | New score | Delta (New - Baseline) | 95% CI of delta | ROC-AUC |
|---|---|---|---|---|---|
| Cleaning | 0.3844 | 0.3809 | -0.0035 | [-0.0046, -0.0026] | 0.6735 |
| Transformation | 0.3844 | 0.3863 | +0.0018 | [+0.0005, +0.0031] | 0.6782 |
| Feature selection | 0.3844 | 0.3877 | +0.0033 | [+0.0017, +0.0046] | 0.6855 |

## How to read this

- **The threshold rule moves F1 more than the data preparation.** It lifts the baseline itself from 0.3647 to 0.3844. Comparing the final model (0.3877) with the baseline under the old rule (0.3647) would mix the two effects, so do not quote that difference as the gain from data preparation.
- **Like for like, data preparation adds +0.0064 F1 (table 1) or +0.0033 F1 (table 2)**, and ROC-AUC rises from 0.6748 to 0.6855.
- **The CIs cover the sampling of test flights only, not training randomness.** Retraining the final model with two other seeds moved test F1 by up to 0.005, which is as large as several of these deltas. ROC-AUC moved by less than 0.001, so it is the more reliable evidence of improvement.
