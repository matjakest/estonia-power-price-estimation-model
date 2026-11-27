"""
Train a LightGBM model to forecast Estonian day-ahead prices
and compare it with naive benchmarks.

Uses the CSV files that fetch_data.py saves in ./data

Usage (Command Prompt, .venv activated):
    python fetch_data.py      # once, to download the history
    python train_lgbm4.py

Output (in ./model_output4):
    predictions.csv          actual vs LightGBM vs naive, test period
    feature_importance.csv   which inputs the model used most
    forecast_plot.png        last 14 days of the test period
"""

from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")  # save plots to file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("data")
OUT = Path("model_output4")
OUT.mkdir(exist_ok=True)
TZ = "Europe/Tallinn"
TEST_DAYS = 60  # last 60 days are kept aside for testing


# ------------------------------------------------------------------
# 1) Load CSV files and put everything on one hourly time axis
# ------------------------------------------------------------------
def load_csv(name, prefix=""):
    """Read one CSV from ./data, return an hourly DataFrame (or None if missing)."""
    path = DATA / f"{name}.csv"
    if not path.exists():
        print(f"  (missing {path.name} - skipped)")
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.select_dtypes("number")
    # Prices are 15-min since Oct 2025 and hourly before; average everything to hourly
    df = df.resample("1h").mean()
    df.columns = [prefix + str(c).strip().replace(" ", "_") for c in df.columns]
    return df


print("Loading data ...")
prices_ee = load_csv("prices_EE")
if prices_ee is None:
    raise SystemExit("data/prices_EE.csv not found - run fetch_data.py first.")

# Neighbouring price zones (only YESTERDAY's prices are used - see features)
NEIGHBOURS = ["FI", "LV", "LT", "SE_3", "SE_4", "PL"]


def load_price(zone):
    p = load_csv(f"prices_{zone}")
    return None if p is None else p.iloc[:, [0]].set_axis([f"price_{zone}"], axis=1)


parts = [
    prices_ee.set_axis(["price_EE"], axis=1),
    *[load_price(z) for z in NEIGHBOURS],
    load_csv("load_EE", "EE_"),
    load_csv("load_FI", "FI_"),
    load_csv("wind_solar_forecast_EE", "EE_fc_"),
    load_csv("wind_solar_forecast_FI", "FI_fc_"),
    load_csv("weather_tallinn", "tln_"),
    load_csv("weather_west_estonia", "west_"),
    load_csv("weather_helsinki", "hel_"),
    load_csv("umm_features"),        # outages from Nord Pool UMMs (fetch_umm.py)
]
df = pd.concat([p for p in parts if p is not None], axis=1)
df.index = df.index.tz_convert(TZ)

# Hours with no reported outage are missing in umm_features -> 0 MW unavailable
umm_cols = [c for c in df.columns if c.startswith("umm_")]
if umm_cols:
    first_umm = df[umm_cols].dropna(how="all").index.min()
    df.loc[df.index >= first_umm, umm_cols] = df.loc[df.index >= first_umm, umm_cols].fillna(0)
    print(f"  added {len(umm_cols)} UMM outage features")

# Keep only inputs that are KNOWN before the day-ahead auction (~noon the day before).
# Actual load is only known afterwards, so it must not be used as an input.
df = df.drop(columns=[c for c in df.columns if "Actual" in c], errors="ignore")


# ------------------------------------------------------------------
# Public holidays (Estonia and Finland) - no extra package needed
# ------------------------------------------------------------------
def easter(year):
    """Easter Sunday (Gregorian calendar, Anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return pd.Timestamp(year, month, day)


def first_saturday(year, month, day_from):
    """First Saturday on or after the given date."""
    d = pd.Timestamp(year, month, day_from)
    return d + pd.Timedelta(days=(5 - d.dayofweek) % 7)


def holidays_ee(year):
    e = easter(year)
    return {pd.Timestamp(year, 1, 1), pd.Timestamp(year, 2, 24),         # New Year, Independence Day
            e - pd.Timedelta(days=2), e, e + pd.Timedelta(days=49),      # Good Friday, Easter, Pentecost
            pd.Timestamp(year, 5, 1), pd.Timestamp(year, 6, 23),         # May Day, Victory Day
            pd.Timestamp(year, 6, 24), pd.Timestamp(year, 8, 20),        # Midsummer, Restoration of Independence
            pd.Timestamp(year, 12, 24), pd.Timestamp(year, 12, 25), pd.Timestamp(year, 12, 26)}


def holidays_fi(year):
    e = easter(year)
    midsummer = first_saturday(year, 6, 20)                              # Saturday 20-26 June
    return {pd.Timestamp(year, 1, 1), pd.Timestamp(year, 1, 6),          # New Year, Epiphany
            e - pd.Timedelta(days=2), e, e + pd.Timedelta(days=1),       # Good Friday, Easter Sun & Mon
            pd.Timestamp(year, 5, 1), e + pd.Timedelta(days=39),         # May Day, Ascension
            midsummer - pd.Timedelta(days=1), midsummer,                 # Midsummer Eve & Day
            first_saturday(year, 10, 31), pd.Timestamp(year, 12, 6),     # All Saints, Independence Day
            pd.Timestamp(year, 12, 24), pd.Timestamp(year, 12, 25), pd.Timestamp(year, 12, 26)}


# ------------------------------------------------------------------
# 2) Features
# ------------------------------------------------------------------
print("Building features ...")
p = df["price_EE"]

# Calendar
df["hour"] = df.index.hour
df["weekday"] = df.index.dayofweek
df["month"] = df.index.month
df["is_weekend"] = (df["weekday"] >= 5).astype(int)

# Holidays: demand on a holiday looks like a Sunday. Days next to a holiday
# (e.g. a Friday "bridge day" after Ascension) are often quieter too.
years = range(df.index.year.min(), df.index.year.max() + 2)
hol_ee = set().union(*(holidays_ee(y) for y in years))
hol_fi = set().union(*(holidays_fi(y) for y in years))
day = pd.Series(df.index.tz_localize(None).normalize(), index=df.index)
one = pd.Timedelta(days=1)
df["holiday_EE"] = day.isin(hol_ee).astype(int)
df["holiday_FI"] = day.isin(hol_fi).astype(int)
df["holiday_EE_tomorrow"] = (day + one).isin(hol_ee).astype(int)
df["holiday_EE_yesterday"] = (day - one).isin(hol_ee).astype(int)
df["workday_EE"] = ((df["is_weekend"] == 0) & (df["holiday_EE"] == 0)).astype(int)
print(f"  holidays: {df['holiday_EE'].sum() // 24} EE days, {df['holiday_FI'].sum() // 24} FI days in the data")

# Lagged prices (yesterday's prices are known when bidding for tomorrow)
df["price_lag_24h"] = p.shift(24)
df["price_lag_48h"] = p.shift(48)
df["price_lag_168h"] = p.shift(168)          # same hour last week
df["price_yday_mean"] = p.shift(24).rolling(24).mean()
df["price_yday_max"] = p.shift(24).rolling(24).max()
df["price_yday_min"] = p.shift(24).rolling(24).min()
# Neighbours: yesterday's price at the same hour, yesterday's daily average,
# and yesterday's spread to Estonia (shows whether the cables were congested).
# Today's neighbour prices are set in the same auction -> NOT known -> dropped.
found = []
for z in NEIGHBOURS:
    col = f"price_{z}"
    if col not in df:
        continue
    found.append(z)
    q = df[col]
    df[f"{z}_price_lag_24h"] = q.shift(24)
    df[f"{z}_price_yday_mean"] = q.shift(24).rolling(24).mean()
    df[f"spread_EE_{z}_lag_24h"] = (p - q).shift(24)
    df[f"spread_EE_{z}_yday_mean"] = (p - q).shift(24).rolling(24).mean()
    # how many hours yesterday Estonia was decoupled from this zone (>1 EUR apart)
    df[f"decoupled_EE_{z}_yday_hours"] = ((p - q).abs() > 1).astype(float).shift(24).rolling(24).sum()
    df = df.drop(columns=col)
print(f"  neighbour price features for: {', '.join(found) or 'none'}")

# Residual load = demand that wind & solar don't cover (key price driver)
renew = [c for c in df.columns if c.startswith("EE_fc_")]
if "EE_Forecasted_Load" in df and renew:
    df["EE_residual_load"] = df["EE_Forecasted_Load"] - df[renew].sum(axis=1)
    # How much tighter/looser tomorrow is than the same hour yesterday:
    # helps the "change" model explain big day-to-day moves
    df["EE_residual_load_change_24h"] = df["EE_residual_load"] - df["EE_residual_load"].shift(24)
for c in renew:
    df[f"{c}_change_24h"] = df[c] - df[c].shift(24)

df = df.dropna(subset=["price_EE", "price_lag_168h", "price_yday_mean"])

TARGET = "price_EE"
FEATURES = [c for c in df.columns if c != TARGET]
print(f"  {len(df):,} hours, {len(FEATURES)} features")


# ------------------------------------------------------------------
# 3) Train / test split by time (never shuffle time series!)
# ------------------------------------------------------------------
split = df.index.max().normalize() - pd.Timedelta(days=TEST_DAYS)
train, test = df[df.index < split], df[df.index >= split]
print(f"  train: {train.index.min():%Y-%m-%d} .. {train.index.max():%Y-%m-%d} ({len(train):,} h)")
print(f"  test:  {test.index.min():%Y-%m-%d} .. {test.index.max():%Y-%m-%d} ({len(test):,} h)")


# ------------------------------------------------------------------
# 4) LightGBM
# ------------------------------------------------------------------
def new_model():
    return lgb.LGBMRegressor(
        objective="l1",          # absolute error: less thrown off by price spikes
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        verbose=-1,
    )


# A) LEVEL model: predicts the price itself (original approach)
print("Training LightGBM (level) ...")
model_level = new_model()
model_level.fit(train[FEATURES], train[TARGET])
pred_level = model_level.predict(test[FEATURES])

# B) CHANGE model: predicts how far the price will be from yesterday's
#    average, then adds yesterday's average back. Same inputs, new target.
print("Training LightGBM (change from yesterday) ...")
ANCHOR = "price_yday_mean"
model_change = new_model()
model_change.fit(train[FEATURES], train[TARGET] - train[ANCHOR])
pred_change = model_change.predict(test[FEATURES]) + test[ANCHOR].to_numpy()


# C) RECENCY-WEIGHTED CHANGE model: recent hours count more in training.
#    weight = 0.5 ** (age_days / HALF_LIFE), with a floor so last winter still counts.
WEIGHT_FLOOR = 0.1
HALF_LIVES = [None, 60, 120, 240]     # None = no weighting (same as model B)
VAL_DAYS = 60                         # validation period just BEFORE the test period


def recency_weights(index, half_life):
    if half_life is None:
        return None
    age_days = np.asarray((index.max() - index).total_seconds()) / 86400
    return np.maximum(0.5 ** (age_days / half_life), WEIGHT_FLOOR)   # plain numpy array


# Choose the half-life on a validation period (never on the test period!)
val_start = train.index.max().normalize() - pd.Timedelta(days=VAL_DAYS)
inner, val = train[train.index < val_start], train[train.index >= val_start]
print(f"\nChoosing half-life on validation period "
      f"{val.index.min():%Y-%m-%d} .. {val.index.max():%Y-%m-%d}:")
val_mae = {}
for hl in HALF_LIVES:
    m = new_model()
    m.fit(inner[FEATURES], inner[TARGET] - inner[ANCHOR],
          sample_weight=recency_weights(inner.index, hl))
    p_val = m.predict(val[FEATURES]) + val[ANCHOR].to_numpy()
    val_mae[hl] = np.abs(p_val - val[TARGET].to_numpy()).mean()
    print(f"  half-life {str(hl) + ' days' if hl else 'none':<10} validation MAE {val_mae[hl]:6.2f}")
HALF_LIFE = min(val_mae, key=val_mae.get)
print(f"  -> chosen: {str(HALF_LIFE) + ' days' if HALF_LIFE else 'no weighting'}")

# Retrain on the full training period with the chosen half-life
print("Training LightGBM (change, recency-weighted) ...")
model_weighted = new_model()
model_weighted.fit(train[FEATURES], train[TARGET] - train[ANCHOR],
                   sample_weight=recency_weights(train.index, HALF_LIFE))
pred_weighted = model_weighted.predict(test[FEATURES]) + test[ANCHOR].to_numpy()


# ------------------------------------------------------------------
# 5) Compare with naive benchmarks
# ------------------------------------------------------------------
results = pd.DataFrame({
    "actual": test[TARGET],
    "lightgbm": pred_level,
    "lightgbm_change": pred_change,
    "lightgbm_weighted": pred_weighted,
    "naive_yesterday": test["price_lag_24h"],
    "naive_last_week": test["price_lag_168h"],
}, index=test.index)

LGB_COLS = ["lightgbm", "lightgbm_change", "lightgbm_weighted"]
MODEL_COLS = ["naive_last_week", "naive_yesterday"] + LGB_COLS
print("\nTest-period error (EUR/MWh). MAE/RMSE: lower is better.")
print("Bias: average (forecast - actual); negative = forecasts too low.")
print(f"{'model':<20}{'MAE':>8}{'RMSE':>8}{'Bias':>8}")
mae = {}
for col in MODEL_COLS:
    err = results[col] - results["actual"]
    mae[col] = err.abs().mean()
    print(f"{col:<20}{mae[col]:>8.2f}{np.sqrt((err ** 2).mean()):>8.2f}{err.mean():>8.2f}")

best_naive = min(mae["naive_last_week"], mae["naive_yesterday"])
print()
for col in LGB_COLS:
    print(f"{col} improvement over best naive: {100 * (1 - mae[col] / best_naive):.1f}%")
best = min(LGB_COLS, key=mae.get)
print(f"Best model: {best}")
model = {"lightgbm": model_level, "lightgbm_change": model_change,
         "lightgbm_weighted": model_weighted}[best]


# ------------------------------------------------------------------
# 6) Save outputs
# ------------------------------------------------------------------
results.index = results.index.tz_localize(None)
results.to_csv(OUT / "predictions.csv")

imp = (pd.Series(model.feature_importances_, index=FEATURES)
         .sort_values(ascending=False))
imp.to_csv(OUT / "feature_importance.csv", header=["importance"])
print(f"\nTop 10 features ({best}):")
print(imp.head(10).to_string())

last = results.iloc[-14 * 24:]
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(last.index, last["actual"], label="Actual", color="black", lw=1.5)
ax.plot(last.index, last["lightgbm"], label="LightGBM (level)", lw=1.2)
ax.plot(last.index, last["lightgbm_change"], label="LightGBM (change)", lw=1.2)
ax.plot(last.index, last["lightgbm_weighted"], label="LightGBM (change, weighted)", lw=1.2)
ax.plot(last.index, last["naive_last_week"], label="Naive (last week)", lw=1, alpha=0.6)
ax.set_ylabel("EUR/MWh")
ax.set_title("Estonian day-ahead price: last 14 days of test period")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "forecast_plot.png", dpi=120)

print(f"\nSaved predictions, feature importance and plot to {OUT.resolve()}")

# ------------------------------------------------------------------
# 7) Interactive HTML report, opened in your browser automatically
# ------------------------------------------------------------------
try:
    import make_report4
    make_report4.build()
except ImportError:
    print("make_report4.py not found next to this script - report skipped.")