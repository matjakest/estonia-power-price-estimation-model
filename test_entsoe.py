"""
Quick test of your ENTSO-E API token.

Usage (Command Prompt, .venv activated):
    set ENTSOE_API_KEY=your-token-here
    python test_entsoe.py

If the variable isn't set, the script asks for the token instead.
"""

import os
import time
from getpass import getpass

import pandas as pd
import requests
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

TOKEN = os.environ.get("ENTSOE_API_KEY") or getpass("Paste your ENTSO-E token: ").strip()

# Test window: yesterday + today (Estonian time)
TZ = "Europe/Tallinn"
END = pd.Timestamp.now(tz=TZ).normalize() + pd.Timedelta(days=1)
START = END - pd.Timedelta(days=2)

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 12)
pd.set_option("display.max_rows", None)   # print all rows, no "..."

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output")
os.makedirs(OUT, exist_ok=True)


def line(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ------------------------------------------------------------------
# 1) Raw REST call - shows the actual XML the API returns
# ------------------------------------------------------------------
line("1) RAW XML: Estonian day-ahead prices (first 1500 characters)")
fmt = "%Y%m%d%H%M"
params = {
    "securityToken": TOKEN,
    "documentType": "A44",                 # day-ahead prices
    "in_Domain": "10Y1001A1001A39I",       # Estonia
    "out_Domain": "10Y1001A1001A39I",
    "periodStart": START.tz_convert("UTC").strftime(fmt),
    "periodEnd": END.tz_convert("UTC").strftime(fmt),
}
r = requests.get("https://web-api.tp.entsoe.eu/api", params=params, timeout=60)
print(f"HTTP status: {r.status_code}")
if r.status_code == 401:
    raise SystemExit("401 Unauthorized - the token is wrong or not activated yet.")
print(r.text[:1500])

# ------------------------------------------------------------------
# 2) Same kind of data through entsoe-py (pandas)
# ------------------------------------------------------------------
client = EntsoePandasClient(api_key=TOKEN)

tests = {
    "Day-ahead prices EE (EUR/MWh)":
        lambda: client.query_day_ahead_prices("EE", start=START, end=END),
    "Day-ahead prices FI (EUR/MWh)":
        lambda: client.query_day_ahead_prices("FI", start=START, end=END),
    "Load EE: forecast vs actual (MW)":
        lambda: client.query_load_and_forecast("EE", start=START, end=END),
    "Wind & solar forecast EE (MW)":
        lambda: client.query_wind_and_solar_forecast("EE", start=START, end=END),
    "Generation by fuel EE (MW)":
        lambda: client.query_generation("EE", start=START, end=END),
    "Physical flow FI -> EE (MW)":
        lambda: client.query_crossborder_flows("FI", "EE", start=START, end=END),
}

results = {}
sheets = {}  # collected for the Excel file
for i, (name, query) in enumerate(tests.items(), start=2):
    line(f"{i}) {name}")
    try:
        data = query()
        results[name] = "OK"
        print(f"Type: {type(data).__name__}, rows: {len(data)}, "
              f"from {data.index.min()} to {data.index.max()}")
        print(data)  # all rows

        # Save to CSV so you can open it in Excel
        csv_name = "".join(ch if ch.isalnum() else "_" for ch in name.split("(")[0]).strip("_")
        csv_path = os.path.join(OUT, f"{csv_name}.csv")
        data.to_csv(csv_path)
        print(f"\nSaved to {csv_path}")
        sheets[csv_name[:31]] = data  # Excel sheet names max 31 chars

        if isinstance(data, pd.Series):
            print(f"\nmin {data.min():.2f} | mean {data.mean():.2f} | max {data.max():.2f}")
    except NoMatchingDataError:
        results[name] = "no data"
        print("No data returned for this period.")
    except Exception as e:
        results[name] = f"FAILED ({type(e).__name__})"
        print(f"Failed: {type(e).__name__}: {e}")
    time.sleep(1)

# ------------------------------------------------------------------
# 8) Weather for the same hours (Open-Meteo, no token needed)
# ------------------------------------------------------------------
WEATHER_POINTS = {
    "Tallinn": (59.44, 24.75),
    "West_Estonia": (58.75, 23.00),   # windy coastal area
    "Helsinki": (60.17, 24.94),
}
WEATHER_VARS = ("temperature_2m,wind_speed_10m,wind_speed_80m,"
                "shortwave_radiation,cloud_cover")

for name, (lat, lon) in WEATHER_POINTS.items():
    title = f"Weather {name}"
    line(f"8) {title}")
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": WEATHER_VARS,
                "start_date": START.strftime("%Y-%m-%d"),
                "end_date": (END - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "timezone": "UTC",
                "wind_speed_unit": "ms",      # m/s instead of km/h
            },
            timeout=60,
        )
        r.raise_for_status()
        df = pd.DataFrame(r.json()["hourly"])
        df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ)
        df = df.set_index("time")
        df = df[(df.index >= START) & (df.index < END)]
        print(f"rows: {len(df)}, from {df.index.min()} to {df.index.max()}")
        print(df)
        df.to_csv(os.path.join(OUT, f"Weather_{name}.csv"))
        sheets[f"Weather_{name}"[:31]] = df
        results[title] = "OK"
    except Exception as e:
        results[title] = f"FAILED ({type(e).__name__})"
        print(f"Failed: {type(e).__name__}: {e}")

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------
line("SUMMARY")
for name, status in results.items():
    print(f"{status:<22} {name}")

# ------------------------------------------------------------------
# Excel: one workbook, one sheet per dataset, opened automatically
# (needs: python -m pip install openpyxl)
# ------------------------------------------------------------------
line("EXCEL")
xlsx_path = os.path.join(OUT, "entsoe_test.xlsx")
try:
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet, data in sheets.items():
            df = data.to_frame("value") if isinstance(data, pd.Series) else data.copy()
            # Excel can't store time zones: convert to Tallinn local time, drop the tz
            df.index = df.index.tz_convert(TZ).tz_localize(None)
            df.index.name = "time (Tallinn)"
            # Flatten multi-level column names if there are any
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [" ".join(map(str, c)).strip() for c in df.columns]
            df.to_excel(writer, sheet_name=sheet)
    print(f"Saved {xlsx_path}")
    if os.name == "nt":       # Windows: open the file in Excel
        os.startfile(xlsx_path)
except ModuleNotFoundError:
    print("openpyxl is missing. Run:  python -m pip install openpyxl")
except PermissionError:
    print("Could not write the Excel file - close it in Excel and run again.")