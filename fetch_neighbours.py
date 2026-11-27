"""
Download day-ahead prices for the extra neighbouring zones
(Sweden SE3 and SE4, Poland) into ./data - takes a few minutes.

Latvia, Lithuania and Finland were already downloaded by fetch_data.py.

Usage (Command Prompt, .venv activated):
    python fetch_neighbours.py
"""

import os
from getpass import getpass

from entsoe import EntsoePandasClient

import fetch_data as fd   # reuses the same dates, folder and save logic

token = os.environ.get("ENTSOE_API_KEY") or getpass("Paste your ENTSO-E token: ").strip()
client = EntsoePandasClient(api_key=token)

for zone in ["SE_3", "SE_4", "PL"]:
    fd.fetch(f"prices_{zone}", client.query_day_ahead_prices, zone, start=fd.START, end=fd.END)

print("\nDone. Now run: python train_lgbm2.py")