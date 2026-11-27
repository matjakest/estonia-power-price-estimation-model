"""
Download HISTORICAL WEATHER FORECASTS (what the forecast said at the time,
not what actually happened) from Open-Meteo's Previous Runs API.

For the day-ahead auction (~noon the day before), only forecasts made before
noon of the previous day are usable. We take the forecast issued 48 hours
before each hour ("previous_day2"), which is always available in time.

Usage (Command Prompt, .venv activated):
    python fetch_weather_forecasts.py

Output (in ./data):
    weather_fc_tallinn.csv, weather_fc_west_estonia.csv, weather_fc_helsinki.csv
    - same column names as the observed weather files, so train_lgbm5.py can
      use them as a drop-in replacement.
"""

import time
from pathlib import Path

import pandas as pd
import requests

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
START = pd.Timestamp("2025-01-01")
END = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
LEAD = "previous_day2"      # forecast issued 48 h before the hour
VARIABLES = ["temperature_2m", "wind_speed_10m", "wind_speed_100m",
             "shortwave_radiation", "cloud_cover"]
POINTS = {
    "tallinn": (59.44, 24.75),
    "west_estonia": (58.75, 23.00),
    "helsinki": (60.17, 24.94),
}
OUT = Path("data")
OUT.mkdir(exist_ok=True)


def fetch_chunk(lat, lon, start, end):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(f"{v}_{LEAD}" for v in VARIABLES),
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    for attempt in range(5):
        r = requests.get(API, params=params, timeout=120)
        if r.status_code == 429:
            print("    rate limited - waiting 60s")
            time.sleep(60)
            continue
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}: {r.text[:300]}")
            r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True)
        # rename "temperature_2m_previous_day2" -> "temperature_2m"
        df.columns = [c.replace(f"_{LEAD}", "") for c in df.columns]
        return df.set_index("time")
    raise RuntimeError("Too many retries")


for name, (lat, lon) in POINTS.items():
    print(f"Fetching weather forecasts for {name} ...")
    frames = []
    # request in 3-month chunks to keep each response small
    for chunk_start in pd.date_range(START, END, freq="3MS"):
        chunk_end = min(chunk_start + pd.offsets.QuarterEnd(0), END)
        try:
            frames.append(fetch_chunk(lat, lon, chunk_start, chunk_end))
            print(f"  {chunk_start:%Y-%m-%d} .. {chunk_end:%Y-%m-%d} ok")
        except Exception as e:
            print(f"  {chunk_start:%Y-%m-%d} .. {chunk_end:%Y-%m-%d} failed: {e}")
        time.sleep(1)
    if frames:
        df = pd.concat(frames)
        df = df[~df.index.duplicated()].sort_index()
        path = OUT / f"weather_fc_{name}.csv"
        df.to_csv(path)
        missing = df.isna().mean().mean() * 100
        print(f"  saved {path}  ({len(df):,} rows, {missing:.1f}% missing values)")

print("\nDone. Now run: python train_lgbm5.py")