"""Rossmann sales forecasting - interactive demo.

Pick a store and see the model's 6-week-ahead daily sales forecast next to its recent
history. The model, aggregates and future promo/opening schedules are precomputed by
train_artifacts.py, so this app never touches the 37 MB training file.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from pandas.api.types import CategoricalDtype

from pipeline import CATEGORICAL_COLS, build_features, predict_sales

ART = Path("artifacts")
st.set_page_config(page_title="Rossmann Sales Forecast", page_icon="🛒", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(ART / "model.joblib")
    meta = json.loads((ART / "meta.json").read_text())
    store_meta = pd.read_csv(ART / "store_meta.csv")
    store_dow_mean = pd.read_csv(ART / "store_dow_mean.csv")
    future = pd.read_csv(ART / "future.csv", parse_dates=["Date"], dtype={"StateHoliday": "string"})
    recent = pd.read_csv(ART / "recent_history.csv", parse_dates=["Date"])
    # rebuild the frozen training-time category dtypes so serving lines up with training
    category_dtypes = {c: CategoricalDtype(categories=meta["category_levels"][c])
                       for c in CATEGORICAL_COLS}
    return model, meta, store_meta, store_dow_mean, future, recent, category_dtypes


model, meta, store_meta, store_dow_mean, future, recent, category_dtypes = load_artifacts()

st.title("🛒 Rossmann Store Sales Forecast")
st.caption(
    "A global LightGBM model forecasting daily sales 6 weeks ahead for 1,115 drugstores. "
    f"Backtested RMSPE {meta['backtest_rmspe']:.3f} +/- {meta['backtest_rmspe_std']:.3f} "
    "(about half the seasonal-naive baseline)."
)

# ---- sidebar controls ----
future_stores = sorted(future["Store"].unique())
with st.sidebar:
    st.header("Controls")
    store_id = st.selectbox("Store", future_stores, index=0,
                            help="Only the 856 stores present in the forecast window are listed.")
    show_history = st.checkbox("Show recent history", value=True)
    st.divider()
    row = store_meta.loc[store_meta["Store"] == store_id].iloc[0]
    st.markdown("**Store profile**")
    st.write({
        "Store type": row["StoreType"],
        "Assortment": row["Assortment"],
        "Competition distance (m)": None if pd.isna(row["CompetitionDistance"]) else int(row["CompetitionDistance"]),
    })

# ---- forecast the selected store ----
store_future = future[future["Store"] == store_id].sort_values("Date").copy()
feats = build_features(store_future, store_meta, store_dow_mean, meta["comp_median"], category_dtypes)
store_future["forecast"] = predict_sales(model, feats, store_future["Open"])

open_days = store_future[store_future["Open"] == 1]
hist = recent[recent["Store"] == store_id].sort_values("Date")

# ---- headline metrics ----
c1, c2, c3 = st.columns(3)
c1.metric("Forecast horizon", f"{store_future['Date'].min().date()} to {store_future['Date'].max().date()}")
c2.metric("Mean sales / open day", f"{open_days['forecast'].mean():,.0f} EUR")
c3.metric("Total forecast (window)", f"{store_future['forecast'].sum():,.0f} EUR")

# ---- chart ----
fig, ax = plt.subplots(figsize=(12, 4.5))
if show_history and len(hist):
    ax.plot(hist["Date"], hist["Sales"], ".-", lw=1, ms=4, color="#333333", label="actual (recent history)")
fo = store_future[store_future["Open"] == 1]
ax.plot(fo["Date"], fo["forecast"], ".-", lw=1.2, ms=4, color="#C44E52", label="forecast (6 weeks ahead)")
if len(hist):
    ax.axvline(hist["Date"].max(), color="#888888", ls=":", lw=1)
ax.set_ylabel("sales (EUR)")
ax.set_title(f"Store {store_id}: recent sales and 6-week forecast")
ax.legend(loc="upper left")
ax.set_ylim(0, None)
fig.tight_layout()
st.pyplot(fig)

st.info(
    "Closed days are forecast as 0 by rule (the model only predicts open-day sales). "
    "The forecast window is the real Kaggle test period, so it relies on each store's "
    "known future opening and promotion calendar - the model cannot run without them."
)

# ---- forecast table ----
with st.expander("Daily forecast table"):
    show = store_future[["Date", "DayOfWeek", "Open", "Promo", "forecast"]].copy()
    show["forecast"] = show["forecast"].round(0)
    st.dataframe(show, use_container_width=True, hide_index=True)

# ---- methodology ----
with st.expander("How this works"):
    st.markdown(
        """
        - **Model:** one global LightGBM across all stores, trained on `log1p(sales)` so it
          optimises a relative error aligned with RMSPE.
        - **Features:** calendar parts, store metadata (type, assortment, log competition
          distance), the known promo/holiday schedule, and a train-only `store x weekday`
          mean-sales aggregate.
        - **Validation:** rolling-origin backtesting over four 6-week windows gives
          RMSPE 0.156 +/- 0.019, beating the seasonal-naive baseline (0.296) on every fold.
        - **Horizon:** 6 weeks (42 days). No feature uses sales newer than the horizon, so
          the model leans on long-run aggregates rather than recent lags.

        Full analysis in `01_rossmann_forecasting.ipynb`.
        """
    )
