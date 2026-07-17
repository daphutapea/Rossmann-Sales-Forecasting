"""Shared feature pipeline for the Rossmann forecasting demo.

Both the artifact builder (train_artifacts.py) and the Streamlit app (app.py) import
`build_features` from here, so the training-time and serving-time feature engineering can
never drift apart. This mirrors the phase-4 feature build in the analysis notebook.
"""
import numpy as np
import pandas as pd

# the exact feature list the model was trained on, in order
FEATURE_COLS = [
    "Store", "DayOfWeek", "Promo", "CompetitionDistance", "SchoolHoliday", "StateHoliday",
    "StoreType", "Assortment", "PromoInterval", "Month", "Day", "WeekOfYear", "Year",
    "store_dow_mean",
]
CATEGORICAL_COLS = ["StoreType", "Assortment", "PromoInterval", "StateHoliday"]


def build_features(frame, store_meta, store_dow_mean, comp_median, category_dtypes=None):
    """Turn raw store-day rows into the model's feature matrix.

    frame          : rows with Store, Date, Open, Promo, StateHoliday, SchoolHoliday, DayOfWeek
    store_meta     : per-store metadata (StoreType, Assortment, CompetitionDistance, PromoInterval)
    store_dow_mean : train-only mean sales per (Store, DayOfWeek)
    comp_median    : train-only median of CompetitionDistance, for filling gaps
    category_dtypes: optional {col: CategoricalDtype} learned at train time, so serving-time
                     categories line up with training-time categories exactly.

    Returns the frame with all feature columns added (FEATURE_COLS present and typed).
    """
    df = frame.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.merge(store_meta, on="Store", how="left")
    df = df.merge(store_dow_mean, on=["Store", "DayOfWeek"], how="left")

    # calendar parts
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Year"] = df["Date"].dt.year

    # competition distance: fill with the train median, then log-compress
    df["CompetitionDistance"] = np.log1p(df["CompetitionDistance"].fillna(comp_median))

    # StateHoliday arrives as "0"/"a"/"b"/"c"; keep it as string before categorising
    df["StateHoliday"] = df["StateHoliday"].astype("string")

    for col in CATEGORICAL_COLS:
        if category_dtypes is not None and col in category_dtypes:
            df[col] = df[col].astype(category_dtypes[col])
        else:
            df[col] = df[col].astype("category")

    return df


def predict_sales(model, features, open_flag):
    """Model predicts log1p(sales); invert, clip at 0, and apply the closed-day rule."""
    pred = np.expm1(model.predict(features[FEATURE_COLS])).clip(min=0)
    pred = np.where(np.asarray(open_flag) == 0, 0.0, pred)
    return pred
