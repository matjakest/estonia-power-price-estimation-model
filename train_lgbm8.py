"""
Train a LightGBM model to forecast Estonian day-ahead prices
and compare it with naive benchmarks.

Uses the CSV files that fetch_data.py saves in ./data

Usage (Command Prompt, .venv activated):
    python fetch_data.py      # once, to download the history
    python fetch_weather_forecasts.py   # once
    python fetch_fuel_prices.py         # once
    python train_lgbm8.py

Output (in ./model_output8):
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")
OUT = Path("model_output8")
OUT.mkdir(exist_ok=True)
TZ = "Europe/Tallinn"
TEST_DAYS = 60  # last 60 days are kept aside for testing
# "fc"  = weather FORECASTS as known before the auction (realistic, from fetch_weather_forecasts.py)
# None  = observed weather (weather_tallinn.csv etc.) - what versions 1-4 used
WEATHER = "fc"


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
    # Weather FORECASTS as they were known before the auction (not observed weather)
    *[load_csv(f"weather_{WEATHER}_{place}" if WEATHER else f"weather_{place}", prefix)
      for place, prefix in [("tallinn", "tln_"), ("west_estonia", "west_"), ("helsinki", "hel_")]],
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

# Gas (TTF) and carbon (EUA) prices - daily, from fetch_fuel_prices.py.
# The auction for day D closes ~noon on D-1, before that day's market close,
# so for day D we use the last closing price from D-2 or earlier (no look-ahead).
fuel_path = DATA / "fuel_prices.csv"
if fuel_path.exists():
    fuel = pd.read_csv(fuel_path, index_col=0, parse_dates=True).sort_index()
    local_day = df.index.tz_localize(None).normalize()
    calendar = pd.date_range(fuel.index.min(), local_day.max() + pd.Timedelta(days=1), freq="D")
    known = fuel.reindex(calendar).ffill().shift(2)      # weekends carry the last close
    for c in known.columns:
        df[f"fuel_{c}"] = known[c].reindex(local_day).to_numpy()
        df[f"fuel_{c}_change_7d"] = (known[c] - known[c].shift(7)).reindex(local_day).to_numpy()
    if {"ttf", "eua"} <= set(known.columns):
        # rough marginal cost of a gas plant: ~50% efficiency, ~0.37 t CO2 per MWh
        df["fuel_gas_plant_cost"] = 2 * df["fuel_ttf"] + 0.37 * df["fuel_eua"]
    print(f"  added fuel price features: {', '.join(known.columns)}")
else:
    print("  (missing fuel_prices.csv - run fetch_fuel_prices.py)")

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

# Full daily price profiles of earlier days: every row (e.g. tomorrow 14:00) gets
# ALL 24 hourly prices of yesterday (D-1), the day before (D-2) and a week ago (D-7)
# as separate inputs - the standard LEAR setup. All of these are known before the
# auction: D-1 prices were set in the previous day's auction.
local = p.copy()
local.index = local.index.tz_localize(None)
profile = (local.groupby([local.index.normalize(), local.index.hour]).mean()
                .unstack())                                   # rows = days, columns = hours 0..23
profile = profile.reindex(pd.date_range(profile.index.min(), profile.index.max(), freq="D"))
row_day = df.index.tz_localize(None).normalize()
new_cols = {}
for lag in [1, 2, 7]:
    vals = profile.shift(lag).reindex(row_day).to_numpy()    # the day `lag` days earlier
    for h in range(24):
        new_cols[f"price_d{lag}_h{h:02d}"] = vals[:, h]
df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1).copy()
print(f"  added daily price profiles: D-1, D-2, D-7 x 24 hours = 72 inputs")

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


# C) LEAR: LASSO-regularised linear regression, the standard benchmark in
#    electricity price forecasting research. One model per hour of the day,
#    same inputs and same "change from yesterday's average" target as model B.
#    LASSO keeps only useful inputs (sets the rest to zero). Being linear, it CAN
#    extrapolate to price levels never seen in training - which trees cannot.
PRICE_LEVEL_COLS = [c for c in FEATURES
                    if ("price" in c) and not c.startswith(("spread", "decoupled", "fuel"))
                    and "change" not in c and c != ANCHOR]


def lear_inputs(X):
    """Price inputs relative to yesterday's average ("how different", not "how high").
    A linear model fed absolute price levels swings wildly when the level jumps."""
    X = X.copy()
    X[PRICE_LEVEL_COLS] = X[PRICE_LEVEL_COLS].sub(X[ANCHOR], axis=0)
    return X.drop(columns=[ANCHOR])


class LEAR:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        X = lear_inputs(X)
        self.models = {}
        for h in range(24):
            m = X["hour"] == h
            self.models[h] = make_pipeline(
                SimpleImputer(strategy="median"),     # LASSO cannot handle missing values
                StandardScaler(),                     # put all inputs on the same scale
                Lasso(alpha=self.alpha, max_iter=5000),
            ).fit(X[m], y[m])
        return self

    def predict(self, X):
        X = lear_inputs(X)
        out = np.empty(len(X))
        for h, model in self.models.items():
            m = (X["hour"] == h).to_numpy()
            if m.any():
                out[m] = model.predict(X[m])
        return out


ALPHAS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
VAL_DAYS = 60   # validation period just BEFORE the test period, used for all choices

val_start = train.index.max().normalize() - pd.Timedelta(days=VAL_DAYS)
inner, val = train[train.index < val_start], train[train.index >= val_start]
y_inner = inner[TARGET] - inner[ANCHOR]
print(f"\nValidation period {val.index.min():%Y-%m-%d} .. {val.index.max():%Y-%m-%d} "
      f"(used to choose LASSO strength and ensemble weight):")


def val_mae(pred):
    return np.abs(pred - val[TARGET].to_numpy()).mean()


lear_val = {}
for a in ALPHAS:
    p_val = LEAR(a).fit(inner[FEATURES], y_inner).predict(val[FEATURES]) + val[ANCHOR].to_numpy()
    lear_val[a] = (val_mae(p_val), p_val)
    print(f"  LEAR alpha {a:<5} validation MAE {lear_val[a][0]:6.2f}")
ALPHA = min(lear_val, key=lambda a: lear_val[a][0])
print(f"  -> chosen alpha: {ALPHA}")

# Ensemble weight: how much LightGBM vs LEAR, chosen on validation
lgb_val = new_model().fit(inner[FEATURES], y_inner).predict(val[FEATURES]) + val[ANCHOR].to_numpy()
lear_v = lear_val[ALPHA][1]
weights = np.round(np.arange(0, 1.01, 0.1), 1)
w_mae = {w: val_mae(w * lgb_val + (1 - w) * lear_v) for w in weights}
W = min(w_mae, key=w_mae.get)
print(f"  validation MAE: LightGBM {val_mae(lgb_val):.2f} | LEAR {val_mae(lear_v):.2f} | "
      f"50/50 {w_mae[0.5]:.2f} | best weight {W:.1f} x LightGBM -> {w_mae[W]:.2f}")

# Retrain LEAR on the full training period and build the ensembles
print("Training LEAR (24 hourly LASSO models) ...")
lear = LEAR(ALPHA).fit(train[FEATURES], train[TARGET] - train[ANCHOR])
pred_lear = lear.predict(test[FEATURES]) + test[ANCHOR].to_numpy()
pred_avg = 0.5 * pred_change + 0.5 * pred_lear
pred_weighted = W * pred_change + (1 - W) * pred_lear


# ------------------------------------------------------------------
# 5) Compare with naive benchmarks
# ------------------------------------------------------------------
results = pd.DataFrame({
    "actual": test[TARGET],
    "lightgbm": pred_level,
    "lightgbm_change": pred_change,
    "lear": pred_lear,
    "ensemble_avg": pred_avg,
    "ensemble_weighted": pred_weighted,
    "naive_yesterday": test["price_lag_24h"],
    "naive_last_week": test["price_lag_168h"],
}, index=test.index)

CANDIDATES = ["lightgbm", "lightgbm_change", "lear", "ensemble_avg", "ensemble_weighted"]
MODEL_COLS = ["naive_last_week", "naive_yesterday"] + CANDIDATES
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
for col in CANDIDATES:
    print(f"{col} improvement over best naive: {100 * (1 - mae[col] / best_naive):.1f}%")
best = min(CANDIDATES, key=mae.get)
print(f"Best model: {best}   (ensemble weight: {W:.1f} LightGBM / {1 - W:.1f} LEAR)")
model = model_change   # feature importance is shown for LightGBM (change)


# ------------------------------------------------------------------
# 6) Save outputs
# ------------------------------------------------------------------
results.index = results.index.tz_localize(None)
results.to_csv(OUT / "predictions.csv")

imp = (pd.Series(model.feature_importances_, index=FEATURES)
         .sort_values(ascending=False))
imp.to_csv(OUT / "feature_importance.csv", header=["importance"])
print("\nTop 10 features (LightGBM change):")
print(imp.head(10).to_string())

last = results.iloc[-14 * 24:]
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(last.index, last["actual"], label="Actual", color="black", lw=1.5)
ax.plot(last.index, last["lightgbm"], label="LightGBM (level)", lw=1.2)
ax.plot(last.index, last["lightgbm_change"], label="LightGBM (change)", lw=1.2)
ax.plot(last.index, last["ensemble_weighted"], label="Ensemble (weighted)", lw=1.2)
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
    import make_report8
    make_report8.build()
except ImportError:
    print("make_report8.py not found next to this script - report skipped.")