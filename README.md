# Estonian Day-Ahead Electricity Price Forecasting

Forecasting next-day hourly electricity prices for the **Estonian bidding zone (EE)** using LightGBM, a LEAR (LASSO) model and their combination. The model uses only information that is available **before the day-ahead auction**.

**Result:** the final model is **about 35% more accurate than the best naive benchmark** (mean absolute error €43.6/MWh vs €66.7/MWh) on a 60-day test period in autumn 2026, one of the most volatile periods for the Estonian market in recent years.

---

## Results

### Final model (version 8: 50/50 combination of LightGBM and LEAR)

Test period: 30 Sep – 29 Nov 2026 (1,464 hours, the last 60 days of the data).

| Model | MAE (€/MWh) | Improvement vs best naive | Bias (€/MWh) |
|---|---|---|---|
| Best naive benchmark ("same as yesterday" / "same as last week") | 66.7 | – | – |
| **Ensemble 50/50 (LightGBM + LEAR)** | **43.6** | **34.6%** | **−10.2** |

- **MAE**: average absolute difference between forecast and actual price per hour.
- **Bias**: average of (forecast − actual); negative means forecasts are too low on average.
- **Naive benchmarks** are the standard reference in price-forecasting research. A model is only useful if it beats them.

### How the model improved, step by step

Each step was tested against the previous one on the same test period. Steps 1–8 were measured on the first full run (test period 28 Sep – 27 Nov 2026); the final numbers above come from a fresh re-run two days later, which explains small differences.

| Version | Change | MAE | vs naive | Bias |
|---|---|---|---|---|
| 1 | LightGBM predicting the price level | 56.3 | 15.5% | – |
| 2 | Predict the **change** from yesterday's average instead | 52.1 | 21.7% | −30.3 |
| 2+ | + holidays, outage data (UMM), Finnish/Latvian/Lithuanian prices | 46.9 | 29.7% | −24.5 |
| 2+ | + Swedish (SE3, SE4) and Polish prices | 44.8 | 32.8% | −17.0 |
| 5 | Observed weather → **weather forecasts known before the auction** | 45.2 | 32.2% | −16.7 |
| 6 | + gas (TTF) and CO₂ (EUA) prices | 45.0 | 32.5% | −18.7 |
| 7 | **Combine LightGBM with LEAR** (50/50) | 44.5 | 33.2% | −10.7 |
| 8 | + full 24-hour price profiles of D-1, D-2, D-7 | **42.8** | **35.8%** | **−9.8** |

Overall: **MAE −24%** and **systematic under-forecasting −68%** compared with the first version.

### What did *not* help (and why)

Negative results are reported on purpose: they show what was tested, not just what worked.

| Experiment | Result | Likely reason |
|---|---|---|
| asinh price transform (v3) | No improvement | Compresses exactly the high prices the model already struggles to reach |
| Recency weighting of training data (v4) | Validation chose "no weighting" | Differences were within noise; the summer validation period resembled last summer more than recent spring data |
| Gas and CO₂ prices (v6) | Almost no change | Their effect is already in yesterday's price, and tree models can't extrapolate to gas levels not seen in training |
| Baltic supply-margin ("tightness") indicator (v9) | Same MAE, higher bias | Built from inputs the model already had separately (outages, load, wind); installed capacity includes mothballed plants |

### Credibility check: no look-ahead

Replacing **observed** weather with **48-hour-ahead weather forecasts** (what a trader would actually have) changed the MAE by less than 1% (€44.8 → €45.2). The results are therefore not inflated by future information.

---

## How it works

### 1. Forecasting setup

- **Target:** Estonian day-ahead price per hour (15-minute prices since Oct 2025 are averaged to hourly).
- **Forecast time:** before the day-ahead auction (~12:00 CET on the day before delivery).
- **Rule:** every input must be known at that moment. Concretely:
  - prices of today and earlier days ✔ (set in earlier auctions); neighbour prices of *tomorrow* ✘ (set in the same auction)
  - load and wind/solar **forecasts** ✔; actual load and generation ✘
  - outage messages **published before the auction** ✔ (each message version is used only from its publication time)
  - gas and CO₂: closing price from **two days before** delivery ✔
  - weather: **forecast issued 48 h before** each hour ✔

### 2. Inputs (features)

| Group | Examples |
|---|---|
| Calendar | hour, weekday, month, weekend, Estonian and Finnish public holidays (incl. Easter-based dates), days next to holidays |
| Own price history | price 24 h / 48 h / 168 h ago; yesterday's mean, min, max; **all 24 hourly prices of D-1, D-2 and D-7** |
| Neighbour prices | yesterday's prices in FI, LV, LT, SE3, SE4, PL; yesterday's spread to Estonia; hours Estonia was decoupled from each neighbour |
| Demand and renewables | load forecasts (EE, FI); wind and solar forecasts (EE, FI); **residual load** (load − wind − solar) and its change vs yesterday |
| Outages (Nord Pool UMM) | MW of generation unavailable per area; MW of cross-border capacity unavailable per border |
| Weather | temperature, wind speed (10 m, 100 m), solar radiation and cloud cover forecasts for Tallinn, western Estonia and Helsinki |
| Fuel | Dutch TTF gas price, EU carbon (EUA) price, 7-day changes, approximate gas-plant cost |

### 3. Models

- **LightGBM (change)**: gradient-boosted trees predicting the **difference between the price and yesterday's average**, which is then added back. This handles shifts in the price level much better than predicting the price directly.
- **LEAR**: the standard benchmark model in electricity-price research. 24 LASSO regressions, **one per hour of the day**, with the same inputs and target. LASSO keeps only the useful inputs. Price inputs are expressed **relative to yesterday's average**, so the linear model stays stable when the price level jumps.
- **Ensemble**: the average of LightGBM and LEAR. Trees capture complex patterns but can't extrapolate beyond seen price levels; the linear model can. Their errors partly cancel, which mainly reduced the bias. A simple **50/50 average** was more robust than weights tuned on the validation period.

### 4. Evaluation

- **Split by time** (never shuffled): training ≈ Jan 2025 – Sep 2026, test = last 60 days.
- **Validation** = the 60 days before the test period. All choices (LASSO strength, ensemble weight, weighting half-life) are made there, never on the test set.
- Metrics: MAE, RMSE (penalises large misses), bias. All compared against naive benchmarks.
- An interactive HTML report is generated after each run (actual vs forecast, error by model, error by hour, daily error, scatter plot, hardest days, feature importance).

---

## Data sources

| Source | Data | Access |
|---|---|---|
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) | day-ahead prices, load and load forecasts, wind/solar forecasts, installed capacity | free API token |
| [Nord Pool REMIT UMM API](https://umm.nordpoolgroup.com) | outage messages for power plants and interconnectors, incl. all message versions | free, no account needed for reading |
| [Open-Meteo](https://open-meteo.com) | historical weather forecasts (Previous Runs API) and observed weather (archive) | free; data under CC BY 4.0 |
| Yahoo Finance (via `yfinance`) | Dutch TTF gas futures (`TTF=F`) | free |

---

## How to run

### 1. Setup (Windows, Python 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate            # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install pandas numpy requests entsoe-py lightgbm scikit-learn matplotlib openpyxl yfinance
```

Save your ENTSO-E API token as an environment variable (once), then open a new terminal:

```bash
setx ENTSOE_API_KEY "your-token-here"
```

The token is never stored in the code. Scripts ask for it if the variable is not set.

### 2. Download the data

| Command | Time | Notes |
|---|---|---|
| `python fetch_data.py` | 15–60 min | Prices, load, wind/solar, observed weather. Can be stopped with Ctrl+C after `wind_solar_forecast_FI.csv` is saved; the remaining datasets are not used by the model. |
| `python fetch_umm.py` | 1–2 h | Nord Pool outage messages. Rate-limited; can be re-run and continues where it stopped. Can run in parallel with the ENTSO-E downloads. |
| `python fetch_weather_forecasts.py` | minutes | 48-hour-ahead weather forecasts |
| `python fetch_fuel_prices.py` | < 1 min | Gas (and CO₂ if available; see note in the file) |
| `python fetch_baltic.py` | 5–20 min | Only needed for version 9 |

All data is saved to `./data` (not included in the repository).

### 3. Train and evaluate

```bash
python train_lgbm8.py
```

Results are written to `./model_output8`, and the HTML report opens automatically in the browser.

---

## Project structure

```
fetch_data.py               ENTSO-E prices, load, renewables + observed weather
fetch_umm.py                Nord Pool UMM outages -> hourly, point-in-time outage features
fetch_weather_forecasts.py  Open-Meteo historical weather forecasts (48 h ahead)
fetch_fuel_prices.py        TTF gas (and EUA carbon) prices
fetch_baltic.py             Latvian/Lithuanian load and renewables, installed capacity (v9)
fetch_neighbours.py         SE3/SE4/PL prices (now included in fetch_data.py)
test_entsoe.py              Quick test of the ENTSO-E token, exports a 2-day Excel file

train_lgbm.py  ... train_lgbm9.py   Model versions 1-9 (see results table)
make_report.py ... make_report9.py  Matching HTML report generators

train_lgbm8.py + make_report8.py    <- final model
```

---

## Limitations

- **One test period**: results come from a single 60-day window in a volatile autumn. A walk-forward evaluation (retraining every week across many months) would show how stable the improvement is.
- **Bias remains negative** (≈ −€10/MWh): the model still under-forecasts the most extreme spikes.
- **Hourly resolution**: the market trades 15-minute products since October 2025; the model forecasts hourly averages.
- **Limited history**: about 20 months of training data, including only one full winter.
- **Carbon prices**: the free Yahoo ticker for EUA stopped returning data; the final run used gas prices only.

## Possible next steps

- Walk-forward evaluation with weekly retraining, and daily re-calibrated LEAR on several window lengths
- Probabilistic forecasts (quantile models + conformal prediction) with reliable uncertainty ranges
- Battery-arbitrage backtest to express forecast quality in euros
- A two-stage model that first predicts Estlink congestion (Estonia decoupling from Finland)
- SHAP explanations for each day's forecast
- Forecasting at 15-minute resolution

---

*Author: Mattias Jakobson, Tallinn University of Technology (TalTech)*
