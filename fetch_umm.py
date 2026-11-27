"""
Download Nord Pool REMIT UMMs (outage messages) - no account needed - and turn
them into hourly model features.

Usage (Command Prompt, .venv activated):
    python fetch_umm.py

Output (in ./data):
    umm/raw_versions.jsonl     every version of every message (cache; reruns only fetch new ones)
    umm_generation.csv         one row per message version x unit x time period
    umm_transmission.csv       same, for cables / borders
    umm_features.csv           hourly features for train_lgbm.py:
                               MW of generation unavailable per area, and
                               MW of cross-border capacity unavailable per border,
                               using ONLY messages published before the day-ahead
                               auction of each day (no look-ahead).
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://ummapi.nordpoolgroup.com/messages"
START = "2025-01-01"          # publication date to start from
PAGE = 200                    # messages per request

# Areas to download (EIC codes). Set AREAS = None to download ALL areas
# (~120k messages in total - takes many hours).
AREAS = {
    "EE": "10Y1001A1001A39I",
    "FI": "10YFI-1--------U",
    "LV": "10YLV-1001A00074",
    "LT": "10YLT-1001A0008Q",
    "SE1": "10Y1001A1001A44P",
    "SE2": "10Y1001A1001A45N",
    "SE3": "10Y1001A1001A46L",
    "SE4": "10Y1001A1001A47J",
    "PL": "10YPL-AREA-----S",
}

OUT = Path("data")
RAW_DIR = OUT / "umm"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RAW = RAW_DIR / "raw_versions.jsonl"

session = requests.Session()


DELAY = 0.6   # seconds between requests; raised automatically if the server complains


def get(url, params=None, tries=8):
    """GET with retries; waits and slows down when the server says 'too many requests'."""
    global DELAY
    for i in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 429:                       # rate limited
                wait = int(r.headers.get("Retry-After", 0)) or 30 * (i + 1)
                DELAY = min(DELAY * 1.5, 5)                # go slower from now on
                print(f"    rate limited - waiting {wait}s (delay now {DELAY:.1f}s)")
                time.sleep(wait)
                continue
            r.raise_for_status()
            time.sleep(DELAY)
            return r.json()
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            wait = 10 * (i + 1)
            print(f"    {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Gave up on {url} after {tries} tries")


# ------------------------------------------------------------------
# 1) List messages (latest version of each), per area, page by page
# ------------------------------------------------------------------
def list_messages():
    latest = {}  # messageId -> latest message object
    area_items = AREAS.items() if AREAS else [("ALL", None)]
    for name, eic in area_items:
        skip, total = 0, None
        while total is None or skip < total:
            params = {"limit": PAGE, "skip": skip, "publicationStartDate": START}
            if eic:
                params["areas"] = eic
            data = get(API, params)
            total = data.get("total", 0)
            items = data.get("items", [])
            if not items:
                break
            for m in items:
                mid = m["messageId"]
                if mid not in latest or m["version"] > latest[mid]["version"]:
                    latest[mid] = m
            skip += len(items)
            print(f"  {name}: {min(skip, total):,} / {total:,} listed")
    return latest


# ------------------------------------------------------------------
# 2) Fetch all versions of each message (cached between runs)
# ------------------------------------------------------------------
def load_cache():
    cache = {}  # (messageId, version) -> message
    if RAW.exists():
        with RAW.open(encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                cache[(m["messageId"], m["version"])] = m
    return cache


def fetch_versions(latest, cache):
    have = {}
    for (mid, v) in cache:
        have[mid] = max(v, have.get(mid, 0))

    todo = [m for mid, m in latest.items() if have.get(mid, 0) < m["version"]]
    print(f"\n{len(todo):,} messages need downloading "
          f"({len(latest) - len(todo):,} already cached)")

    failed = 0
    with RAW.open("a", encoding="utf-8") as f:
        for i, m in enumerate(todo, 1):
            mid = m["messageId"]
            if m["version"] == 1:
                versions = [m]           # only one version exists - no extra request
            else:
                try:
                    versions = get(f"{API}/{mid}")
                except Exception as e:   # skip this one; it is retried on the next run
                    failed += 1
                    print(f"    skipped {mid}: {type(e).__name__}")
                    continue
                if isinstance(versions, dict):
                    versions = [versions]
            for v in versions:
                key = (v["messageId"], v["version"])
                if key not in cache:
                    cache[key] = v
                    f.write(json.dumps(v) + "\n")
            if i % 100 == 0:
                f.flush()
                print(f"  {i:,} / {len(todo):,}")
    if failed:
        print(f"  {failed} messages skipped - run the script again to fetch them")
    return cache


# ------------------------------------------------------------------
# 3) Flatten to tables
# ------------------------------------------------------------------
def ts(s):
    return pd.to_datetime(s, utc=True, format="ISO8601")


def flatten(cache):
    gen, trans = [], []
    for m in cache.values():
        base = {
            "messageId": m["messageId"],
            "version": m["version"],
            "publicationDate": m.get("publicationDate"),
            "messageType": m.get("messageType"),
            "eventStatus": m.get("eventStatus"),            # 3 = cancelled
            "unavailabilityType": m.get("unavailabilityType"),  # 1 = planned, 2 = unplanned
            "reason": (m.get("unavailabilityReason") or "")[:200],
            "publisher": m.get("publisherName"),
        }
        for u in m.get("generationUnits") or []:
            for p in u.get("timePeriods") or []:
                gen.append({**base,
                            "unit": u.get("name"),
                            "unitEic": u.get("eic"),
                            "plant": u.get("productionUnitName"),
                            "area": u.get("areaName"),
                            "fuelType": u.get("fuelType"),
                            "installedCapacity": u.get("installedCapacity"),
                            "unavailableCapacity": p.get("unavailableCapacity"),
                            "availableCapacity": p.get("availableCapacity"),
                            "eventStart": p.get("eventStart"),
                            "eventStop": p.get("eventStop")})
        for u in m.get("transmissionUnits") or []:
            for p in u.get("timePeriods") or []:
                trans.append({**base,
                              "line": u.get("name"),
                              "fromArea": u.get("inAreaName"),
                              "toArea": u.get("outAreaName"),
                              "installedCapacity": u.get("installedCapacity"),
                              "unavailableCapacity": p.get("unavailableCapacity"),
                              "availableCapacity": p.get("availableCapacity"),
                              "eventStart": p.get("eventStart"),
                              "eventStop": p.get("eventStop")})
    gen, trans = pd.DataFrame(gen), pd.DataFrame(trans)
    for df in (gen, trans):
        if not df.empty:
            for c in ["publicationDate", "eventStart", "eventStop"]:
                df[c] = ts(df[c])
    return gen, trans


# ------------------------------------------------------------------
# 4) Hourly features, point-in-time correct
# ------------------------------------------------------------------
def hourly_features(df, key_cols, unit_col, prefix):
    """
    For each delivery day D, use only message versions published before the
    day-ahead auction (D-1 at 11:00 UTC ~ 12:00 CET gate closure).
    Takes the latest such version of every message, drops cancelled ones,
    and sums unavailable MW per hour and per key (area or border).
    """
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["eventStart", "eventStop", "unavailableCapacity"])
    first = df["eventStart"].min().normalize()
    last = df["eventStop"].max().normalize()
    first = max(first, pd.Timestamp(START, tz="UTC"))
    last = min(last, pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=2))

    frames = []
    for day in pd.date_range(first, last, freq="D"):
        cutoff = day - pd.Timedelta(hours=13)          # D-1 11:00 UTC
        day_end = day + pd.Timedelta(days=1)
        known = df[df["publicationDate"] <= cutoff]
        if known.empty:
            continue
        # latest known version of each message
        latest_v = known.groupby("messageId")["version"].transform("max")
        known = known[(known["version"] == latest_v) & (known["eventStatus"] != 3)]
        # periods overlapping this day
        rows = known[(known["eventStart"] < day_end) & (known["eventStop"] > day)]
        if rows.empty:
            continue
        hours = pd.date_range(day, day_end, freq="1h", inclusive="left")
        for _, r in rows.iterrows():
            h = hours[(hours >= r["eventStart"].floor("1h")) & (hours < r["eventStop"])]
            if len(h):
                frames.append(pd.DataFrame({
                    "time": h, "key": "_".join(str(r[c]) for c in key_cols),
                    "unit": r[unit_col], "mw": r["unavailableCapacity"]}))
    if not frames:
        return pd.DataFrame()
    long = pd.concat(frames)
    # same unit in several messages -> count it once (max), then sum units
    long = long.groupby(["time", "key", "unit"])["mw"].max().groupby(["time", "key"]).sum()
    wide = long.unstack("key").fillna(0)
    wide.columns = [f"{prefix}{c}" for c in wide.columns]
    return wide


if __name__ == "__main__":
    print("Listing messages ...")
    latest = list_messages()
    cache = fetch_versions(latest, load_cache())

    print("\nFlattening ...")
    gen, trans = flatten(cache)
    gen.to_csv(OUT / "umm_generation.csv", index=False)
    trans.to_csv(OUT / "umm_transmission.csv", index=False)
    print(f"  generation rows: {len(gen):,}   transmission rows: {len(trans):,}")

    print("Building hourly features (point-in-time) ...")
    g = hourly_features(gen, ["area"], "unitEic", "umm_gen_unavail_")
    t = hourly_features(trans, ["fromArea", "toArea"], "line", "umm_trans_unavail_")
    feats = pd.concat([g, t], axis=1).fillna(0).sort_index()
    feats.index.name = "time"
    feats.to_csv(OUT / "umm_features.csv")
    print(f"  saved data/umm_features.csv  ({len(feats):,} hours, {feats.shape[1]} columns)")
    print("\nDone.")
