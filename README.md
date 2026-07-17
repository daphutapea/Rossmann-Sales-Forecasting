---
title: Rossmann Sales Forecast
emoji: 🛒
colorFrom: red
colorTo: blue
sdk: streamlit
sdk_version: 1.44.0
app_file: app.py
pinned: false
short_description: 6-week demand forecasting for 1,115 Rossmann stores (LightGBM)
---

# Rossmann Store Sales - Demand Forecasting

Forecasting daily sales **6 weeks ahead** for 1,115 Rossmann drugstores, to support staffing
and stock planning. A single global **LightGBM** model reaches **RMSPE 0.156 +/- 0.019**
(rolling-origin backtested) - roughly **half the error** of a seasonal-naive baseline, and
within reach of the Kaggle competition winner's ~0.10.

The project is deliberately methodology-first: baselines before models, honest backtesting
instead of a single lucky split, error analysis by segment, and a Diebold-Mariano significance
test for a candidate feature.

**Live demo:** pick a store and see its 6-week forecast against recent history.

## Results

| Model | Scope | Backtested RMSPE | MAE (EUR) |
|-------|-------|------------------|-----------|
| Naive (last value) | all stores | - | 1,626 |
| Seasonal naive (weekday) | all stores | 0.296 +/- 0.046 | 1,487 |
| SARIMA + promo exog | 4 sample stores | 0.13 - 0.23 (per store) | - |
| **Global LightGBM** | all 1,115 stores | **0.156 +/- 0.019** | **696** |
| Kaggle winner (reference) | different window | ~0.10 | - |

Average open store-day is ~6,956 EUR, so MAE 696 is about **10% off in euro terms**.

## The analysis, in one line per phase

1. **EDA + decomposition/ACF** - the dominant cycle is the 14-day **promotion schedule**, not
   intrinsic seasonality.
2. **SARIMA (per store)** - proves promotions are causal: plain SARIMA loses to the naive
   baseline on 3 of 4 stores, and only wins once `Promo` is added as an exogenous regressor.
   Does not scale to 1,115 stores.
3. **Global LightGBM** - one model, all stores, log-target aligned with RMSPE, leakage-safe
   train-only aggregates. RMSPE 0.148 on the holdout.
4. **Rolling-origin backtesting** - 4 windows, learned quantities re-fit per fold. 0.156 +/-
   0.019, beats the baseline on every fold with 2.5x less variance.
5. **Error analysis** - `store x weekday` mean dominates feature importance (~7x the next);
   `Promo` is #2, confirming phases 1-2. Store types a and c are hardest.
6. **Inference** - retrained on all history and applied to the real Kaggle test window.
7. **Diebold-Mariano test** - a `store x weekday x promo` feature is borderline positive
   (p = 0.049); documented as the top next step rather than silently adopted.

Full write-up: [`01_rossmann_forecasting.ipynb`](01_rossmann_forecasting.ipynb).

## Run the demo locally

```bash
pip install -r requirements.txt
python train_artifacts.py     # builds artifacts/ from data/ (see below); run once
streamlit run app.py
```

## Data

The data is **not committed** (the training file alone is ~37 MB). Fetch it from the fast.ai
mirror of the Kaggle Rossmann Store Sales competition:

```bash
mkdir -p data && cd data
curl -L -o rossmann.tgz https://files.fast.ai/part2/lesson14/rossmann.tgz
tar -xzf rossmann.tgz
```

That provides `train.csv`, `test.csv`, `store.csv` (used here) plus bonus `weather.csv`,
`googletrend.csv`, `store_states.csv` and `state_names.csv`. Original competition:
<https://www.kaggle.com/competitions/rossmann-store-sales>.

## Files

```
01_rossmann_forecasting.ipynb  # full analysis, phases 1-7 + references
app.py                         # Streamlit demo
pipeline.py                    # shared feature engineering (train + serve, no drift)
train_artifacts.py             # regenerates artifacts/ from data/
artifacts/                     # small serving files (model + aggregates + schedules)
requirements.txt
data/                          # NOT committed - fetch as above
```

## Method notes

- **Metric:** RMSPE, matching the Kaggle competition; MAE reported alongside for a euro-scale
  reading. Closed days are predicted 0 by rule and excluded from scoring.
- **Leakage discipline:** the 6-week horizon forbids any feature using sales newer than 42
  days, so the model relies on long-run aggregates. All train-only quantities are re-fit inside
  each backtest fold.
- **Reproducibility:** `sales` is sorted by (Store, Date) before training - LightGBM sums
  gradients in row order, so a different order gives slightly different trees.
