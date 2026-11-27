"""
Download the extra Baltic data that version 9 needs:
  - Latvian and Lithuanian load forecasts
  - Latvian and Lithuanian wind & solar forecasts
  - installed generation capacity by type for Estonia, Latvia and Lithuania
    (to know how much controllable plant capacity exists)

Usage (Command Prompt, .venv activated):
    python fetch_baltic.py
Takes roughly 5-20 minutes, depending on how busy ENTSO-E is.
"""

import os
from getpass import getpass

import pandas as pd
from entsoe import EntsoePandasClient

import fetch_data as fd   # same dates, folder and save logic as fetch_data.py

token = os.environ.get("ENTSOE_API_KEY") or getpass("Paste your ENTSO-E token: ").strip()
client = EntsoePandasClient(api_key=token)

for zone in ["LV", "LT"]:
    fd.fetch(f"load_{zone}", client.query_load_and_forecast, zone, start=fd.START, end=fd.END)
    fd.fetch(f"wind_solar_forecast_{zone}", client.query_wind_and_solar_forecast,
             zone, start=fd.START, end=fd.END)

# Installed capacity is published once a year; ask from the start of the first year
cap_start = pd.Timestamp(f"{fd.START.year}-01-01", tz="Europe/Tallinn")
for zone in ["EE", "LV", "LT"]:
    fd.fetch(f"installed_capacity_{zone}", client.query_installed_generation_capacity,
             zone, start=cap_start, end=fd.END)

print("\nDone. Now run: python train_lgbm9.py")