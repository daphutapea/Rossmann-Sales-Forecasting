"""Regenerate the artifacts the Streamlit demo serves.

Trains the final LightGBM on all available history (matching section 13 of the notebook)
and writes small, self-contained files to artifacts/ so the app never needs the 37 MB
train.csv. Run once after obtaining the data:

    python train_artifacts.py

Row-order note: sales is sorted by (Store, Date) before training. LightGBM accumulates
gradients in row order, so a different order gives slightly different trees. Sorting keeps
this reproducible and matching the notebook.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from pipeline import FEATURE_COLS, CATEGORICAL_COLS, build_features

DATA = Path("data")
ART = Path("artifacts")
ART.mkdir(exist_ok=True)
SEED = 42
STORE_META_COLS = ["Store", "StoreType", "Assortment", "CompetitionDistance", "PromoInterval"]


def main():
    sales = pd.read_csv(DATA / "train.csv", parse_dates=["Date"], dtype={"StateHoliday": "string"})
    sales = sales.sort_values(["Store", "Date"]).reset_index(drop=True)
    store = pd.read_csv(DATA / "store.csv")
    store_meta = store[STORE_META_COLS].copy()

    # train-only learned quantities
    train = sales[(sales["Open"] == 1) & (sales["Sales"] > 0)].copy()
    store_dow_mean = (train.groupby(["Store", "DayOfWeek"])["Sales"].mean()
                      .reset_index().rename(columns={"Sales": "store_dow_mean"}))
    comp_median = float(store_meta["CompetitionDistance"].median())

    # build the training matrix and fit
    feats = build_features(train, store_meta, store_dow_mean, comp_median)
    category_dtypes = {c: feats[c].dtype for c in CATEGORICAL_COLS}   # freeze the categories
    y = np.log1p(train["Sales"])
    model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=SEED, verbose=-1)
    model.fit(feats[FEATURE_COLS], y, categorical_feature=CATEGORICAL_COLS)
    print(f"trained on {len(train):,} rows | {train['Date'].min().date()} to {train['Date'].max().date()}")

    # the genuine future window (Kaggle test set), carries Open/Promo schedules
    future = pd.read_csv(DATA / "test.csv", parse_dates=["Date"], dtype={"StateHoliday": "string"})
    future["Open"] = future["Open"].fillna(1)

    # last 8 weeks of real sales per store, for plotting context in the app
    cutoff = sales["Date"].max() - pd.Timedelta(days=56)
    recent = sales[(sales["Date"] > cutoff) & (sales["Open"] == 1) & (sales["Sales"] > 0)]
    recent = recent[["Store", "Date", "Sales"]].copy()

    # persist everything the app needs (all small)
    joblib.dump(model, ART / "model.joblib")
    store_meta.to_csv(ART / "store_meta.csv", index=False)
    store_dow_mean.to_csv(ART / "store_dow_mean.csv", index=False)
    future.to_csv(ART / "future.csv", index=False)
    recent.to_csv(ART / "recent_history.csv", index=False)
    meta = {
        "comp_median": comp_median,
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "category_levels": {c: list(map(str, category_dtypes[c].categories)) for c in CATEGORICAL_COLS},
        "train_end": str(train["Date"].max().date()),
        "future_start": str(future["Date"].min().date()),
        "future_end": str(future["Date"].max().date()),
        "backtest_rmspe": 0.156,
        "backtest_rmspe_std": 0.019,
        "lightgbm_version": lgb.__version__,
    }
    (ART / "meta.json").write_text(json.dumps(meta, indent=2))

    sizes = {p.name: f"{p.stat().st_size/1024:.0f} KB" for p in sorted(ART.iterdir())}
    print("artifacts written:", sizes)


if __name__ == "__main__":
    main()
