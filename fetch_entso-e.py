"""
Download power market data for Estonia (and neighbours) from ENTSO-E,
plus weather from Open-Meteo, and save everything as CSV files in ./data

Usage (Command Prompt, with your .venv activated):
    set ENTSOE_API_KEY=your-token-here
    python fetch_data.py

Weather works without a token, so you can test that part right away.
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

# ---------------- Settings ----------------
START = pd.Timestamp("2025-01-01", tz="Europe/Tallinn")
END = pd.Timestamp("2026-11-20", tz="Europe/Tallinn")
OUT = Path("data")
OUT.mkdir(exist_ok=True)

# Weather points (lat, lon): Tallinn, a W-Estonia wind area, Helsinki
WEATHER_POINTS = {
    "tallinn": (59.44, 24.75),
    "west_estonia": (58.75, 23.00),
    "helsinki": (60.17, 24.94),
}


def save(obj, name):
    """Save a pandas Series/DataFrame to CSV and print a short summary."""
    if isinstance(obj, pd.Series):
        obj = obj.to_frame(name)
    path = OUT / f"{name}.csv"
    obj.to_csv(path)
    print(f"  saved {path}  ({len(obj):,} rows)")


def fetch(name, func, *args, **kwargs):
    """Call one ENTSO-E query, save it, and keep going if it fails."""
    print(f"Fetching {name} ...")
    try:
        save(func(*args, **kwargs), name)
    except NoMatchingDataError:
        print("  no data for this period/area")
    except Exception as e:  # keep going even if one dataset fails
        print(f"  failed: {type(e).__name__}: {e}")
    time.sleep(1)  # be polite to the API


# ---------------- ENTSO-E ----------------
def fetch_entsoe():
    token = os.environ.get("ENTSOE_API_KEY")
    if not token:
        print("ENTSOE_API_KEY not set - skipping ENTSO-E data.\n")
        return

    c = EntsoePandasClient(api_key=token)
    s, e = START, END

    # Prices
    for zone in ["EE", "FI", "LV", "LT"]:
        fetch(f"prices_{zone}", c.query_day_ahead_prices, zone, start=s, end=e)
    fetch("imbalance_prices_EE", c.query_imbalance_prices, "EE", start=s, end=e)

    # Load: actual + day-ahead forecast
    for zone in ["EE", "FI"]:
        fetch(f"load_{zone}", c.query_load_and_forecast, zone, start=s, end=e)

    # Wind & solar forecasts, actual generation by fuel
    for zone in ["EE", "FI"]:
        fetch(f"wind_solar_forecast_{zone}", c.query_wind_and_solar_forecast, zone, start=s, end=e)
        fetch(f"generation_{zone}", c.query_generation, zone, start=s, end=e)

    # Cross-border: physical flows and day-ahead transfer capacity
    for a, b in [("EE", "FI"), ("FI", "EE"), ("EE", "LV"), ("LV", "EE")]:
        fetch(f"flow_{a}_{b}", c.query_crossborder_flows, a, b, start=s, end=e)
        fetch(f"ntc_{a}_{b}", c.query_net_transfer_capacity_dayahead, a, b, start=s, end=e)

    # Outages (e.g. Olkiluoto 3 in FI) - can be slow
    fetch("outages_generation_FI", c.query_unavailability_of_generation_units, "FI", start=s, end=e)


# ---------------- Weather (no token needed) ----------------
def fetch_weather():
    url = "https://archive-api.open-meteo.com/v1/archive"
    for name, (lat, lon) in WEATHER_POINTS.items():
        print(f"Fetching weather_{name} ...")
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": START.strftime("%Y-%m-%d"),
            "end_date": END.strftime("%Y-%m-%d"),
            "hourly": "temperature_2m,wind_speed_100m,shortwave_radiation,cloud_cover",
            "timezone": "UTC",
        }
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            df = pd.DataFrame(r.json()["hourly"])
            df["time"] = pd.to_datetime(df["time"], utc=True)
            save(df.set_index("time"), f"weather_{name}")
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    fetch_weather()
    fetch_entsoe()
    print("\nDone. Files are in the 'data' folder.")