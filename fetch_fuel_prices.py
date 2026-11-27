"""
Download daily gas (Dutch TTF) and carbon (EU ETS allowance, EUA) prices
from Yahoo Finance.

Needs one extra package (once):
    python -m pip install yfinance

Usage:
    python fetch_fuel_prices.py

Output: data/fuel_prices.csv  (one row per trading day: ttf, eua in EUR)

If Yahoo has no data for a ticker, you can instead download the daily history
as CSV from e.g. investing.com and save it as data/ttf_manual.csv or
data/eua_manual.csv with columns: date,close  - the script will use it.
"""

from pathlib import Path

import pandas as pd

OUT = Path("data")
OUT.mkdir(exist_ok=True)
START = "2024-12-01"   # a little before the price data, so lags exist from day 1

TICKERS = {
    "ttf": "TTF=F",    # Dutch TTF natural gas, front month, EUR/MWh
    "eua": "ECF=F",    # EU carbon allowance futures, EUR/tonne CO2
}


def from_yahoo(ticker):
    import yfinance as yf
    df = yf.download(ticker, start=START, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    close = df["Close"]
    if isinstance(close, pd.DataFrame):   # newer yfinance returns one column per ticker
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.dropna()


def from_manual(name):
    path = OUT / f"{name}_manual.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    s = pd.Series(pd.to_numeric(df["close"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["date"], dayfirst=False).dt.normalize())
    return s.dropna().sort_index()


series = {}
for name, ticker in TICKERS.items():
    s = from_manual(name)
    source = f"{name}_manual.csv"
    if s is None:
        try:
            s, source = from_yahoo(ticker), f"Yahoo {ticker}"
        except ModuleNotFoundError:
            raise SystemExit("yfinance is missing. Run:  python -m pip install yfinance")
        except Exception as e:
            print(f"  {name}: Yahoo failed ({type(e).__name__}: {e})")
            s = None
    if s is None or s.empty:
        print(f"  {name}: NO DATA - see the note at the top of this file")
        continue
    series[name] = s
    print(f"  {name}: {len(s)} days from {source}, "
          f"{s.index.min():%Y-%m-%d} .. {s.index.max():%Y-%m-%d}, "
          f"last {s.iloc[-1]:.2f}")

if not series:
    raise SystemExit("No fuel prices downloaded.")

df = pd.DataFrame(series)
df.index.name = "date"
df.to_csv(OUT / "fuel_prices.csv")
print(f"\nSaved data/fuel_prices.csv ({len(df)} trading days). Now run: python train_lgbm6.py")