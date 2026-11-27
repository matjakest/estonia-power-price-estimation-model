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
from getpass import getpass
from pathlib import Path

import pandas as pd
import requests
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

# ---------------- Settings ----------------
START = pd.Timestamp("2025-01-01", tz="Europe/Tallinn")
# Up to and including tomorrow (tomorrow's day-ahead prices are published ~13:00)
END = pd.Timestamp.now(tz="Europe/Tallinn").normalize() + pd.Timedelta(days=2)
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
    obj = obj[obj.index < END]  # entsoe-py includes the END point; drop it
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
    token = os.environ.get("ENTSOE_API_KEY") or getpass(
        "Paste your ENTSO-E token (Enter to skip): ").strip()
    if not token:
        print("No token - skipping ENTSO-E data.\n")
        return

    c = EntsoePandasClient(api_key=token)
    s, e = START, END

    # Prices
    for zone in ["EE", "FI", "LV", "LT", "SE_3", "SE_4", "PL"]:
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
    # The archive lags a few days behind, so the most recent days come from
    # the forecast service instead, and the two parts are joined together.
    archive_end = pd.Timestamp.now(tz="Europe/Tallinn").normalize() - pd.Timedelta(days=7)
    parts = [
        ("https://archive-api.open-meteo.com/v1/archive", START, archive_end),
        ("https://api.open-meteo.com/v1/forecast",
         archive_end + pd.Timedelta(days=1), END - pd.Timedelta(days=1)),
    ]
    for name, (lat, lon) in WEATHER_POINTS.items():
        print(f"Fetching weather_{name} ...")
        frames = []
        for url, start, end in parts:
            # The forecast service has wind at 80 m and 120 m instead of 100 m
            is_archive = "archive" in url
            wind = "wind_speed_100m" if is_archive else "wind_speed_80m,wind_speed_120m"
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": start.strftime("%Y-%m-%d"),
                "end_date": end.strftime("%Y-%m-%d"),
                "hourly": f"temperature_2m,{wind},shortwave_radiation,cloud_cover",
                "wind_speed_unit": "ms",  # m/s instead of km/h
                "timezone": "UTC",
            }
            try:
                r = requests.get(url, params=params, timeout=120)
                r.raise_for_status()
                df = pd.DataFrame(r.json()["hourly"])
                df["time"] = pd.to_datetime(df["time"], utc=True)
                if not is_archive:  # approximate 100 m wind as the 80/120 m average
                    df["wind_speed_100m"] = df[["wind_speed_80m", "wind_speed_120m"]].mean(axis=1)
                    df = df.drop(columns=["wind_speed_80m", "wind_speed_120m"])
                frames.append(df.set_index("time"))
            except Exception as e:
                print(f"  failed ({url.split('/')[2]}): {type(e).__name__}: {e}")
                if isinstance(e, requests.HTTPError):  # Open-Meteo explains the reason
                    print(f"  reason: {e.response.text[:300]}")
        if frames:
            df = pd.concat(frames)
            df = df[~df.index.duplicated(keep="first")].sort_index()
            save(df, f"weather_{name}")


if __name__ == "__main__":
    fetch_weather()
    fetch_entsoe()
    print("\nDone. Files are in the 'data' folder.")