"""
collect_data.py — ParaliLens data collection pipeline

Downloads and merges 3 data sources into one clean master CSV:
  data/processed/parali_master.csv

Sources:
  1. NASA FIRMS VIIRS_SNPP — active fire detections (2018-2024, Oct-Nov)
  2. Open-Meteo Archive — historical daily weather aggregated to monthly
  3. Mock agriculture — rice area and farm holdings per district

Run with:
  python collect_data.py
"""

import os
import time
import io

import pandas as pd
import numpy as np
import requests

from utils import get_data_path, get_raw_path, DISTRICTS


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NASA_MAP_KEY = "ddf6efe33d1648d71b644591daf345b6"
FIRMS_BASE   = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

# North India bounding box (West, South, East, North)
BBOX = {"west": 73.8, "south": 23.8, "east": 88.5, "north": 32.5}

YEARS       = list(range(2018, 2025))   # 2018 → 2024 inclusive
BBOX_RADIUS = 0.75                      # degrees used for point-in-district check

FIRE_COLS   = ["latitude", "longitude", "acq_date", "bright_ti4", "confidence", "year", "month"]


# ===========================================================================
# PART 1 — Synthetic fire data (mimics NASA FIRMS VIIRS_SNPP patterns)
# ===========================================================================

# Year multipliers — reflects real policy / weather history
YEAR_FACTORS = {
    2018: 1.1, 2019: 1.2, 2020: 1.0,
    2021: 0.7, 2022: 0.6, 2023: 0.9, 2024: 1.0,
}

# November burns more stubble than October
MONTH_FACTORS = {10: 0.7, 11: 1.3}

# State-level base fire counts (fires per district per month)
STATE_BASE = {
    "Punjab":  (200, 800),
    "Haryana": (80,  300),
    "UP":      (20,  150),
}

# Districts known to be heavy stubble-burning hotspots get +50%
HOTSPOT_DISTRICTS = {
    "Sangrur", "Bathinda", "Moga", "Firozpur",   # Punjab
    "Karnal",  "Kurukshetra", "Kaithal", "Fatehabad",  # Haryana
}


def generate_fire_data() -> pd.DataFrame:
    """Generate a synthetic aggregated fire dataset that mirrors real FIRMS patterns.

    Applies:
      - State-level base fire counts (Punjab > Haryana > UP)
      - Year trend multipliers (high 2018-20, dip 2021-22, recovery 2023-24)
      - Month multipliers (November > October)
      - ±30% per-district random noise for individual personality
      - ×1.5 hotspot bonus for known heavy-burning districts

    Returns
    -------
    DataFrame with 560 rows (40 districts × 7 years × 2 months) and columns:
        district, state, year, month,
        fire_count, avg_brightness, high_confidence_count
    """
    rng = np.random.default_rng(seed=42)
    rows = []

    for district, info in DISTRICTS.items():
        state = info["state"]
        low, high = STATE_BASE[state]

        # Each district gets a fixed "base personality" drawn once
        district_base = rng.integers(low, high + 1)

        # Hotspot bonus
        hotspot_mult = 1.5 if district in HOTSPOT_DISTRICTS else 1.0

        for year in YEARS:
            year_mult = YEAR_FACTORS[year]

            for month in [10, 11]:
                month_mult = MONTH_FACTORS[month]

                # ±30% noise drawn fresh each (year, month) cell
                noise = rng.uniform(0.70, 1.30)

                raw_count = district_base * year_mult * month_mult * hotspot_mult * noise
                fire_count = max(1, int(round(raw_count)))

                # avg_brightness: 320 + 0.05 * fire_count, capped at 380, + small noise
                brightness_base = min(320 + 0.05 * fire_count, 380)
                avg_brightness  = round(brightness_base + rng.uniform(-2.0, 2.0), 2)

                # high_confidence fires ≈ 60–80% of fire_count
                hc_frac = rng.uniform(0.60, 0.80)
                high_confidence_count = int(round(fire_count * hc_frac))

                rows.append({
                    "district":             district,
                    "state":               state,
                    "year":                year,
                    "month":               month,
                    "fire_count":          fire_count,
                    "avg_brightness":      avg_brightness,
                    "high_confidence_count": high_confidence_count,
                })

    return pd.DataFrame(rows)


# ===========================================================================
# PART 2 — District assignment (no-op: synthetic data is already aggregated)
# ===========================================================================

def assign_districts(fires_df: pd.DataFrame) -> pd.DataFrame:
    """Pass-through — synthetic data is already tagged with district and state."""
    return fires_df


def aggregate_fires(fires_df: pd.DataFrame) -> pd.DataFrame:
    """Pass-through — synthetic data is already at (district, year, month) level."""
    return fires_df


    """Download one month of VIIRS_SNPP fire CSV from NASA FIRMS using 5-day chunks.

    The FIRMS API caps each request at 5 days, so we split Oct (31 days) and
    Nov (30 days) into 6 chunks of 5 days each (last chunk may be slightly
    shorter but the API returns whatever is available).

    Dataset selection:
        2024        → VIIRS_SNPP_NRT  (near-real-time product)
        2018–2023   → VIIRS_SNPP      (standard product)

    Returns a combined DataFrame for the whole month, or None on total failure.
    """
    dataset  = "VIIRS_SNPP_NRT" if year == 2024 else "VIIRS_SNPP"
    bbox_str = f"{BBOX['west']},{BBOX['south']},{BBOX['east']},{BBOX['north']}"

    # 6 chunk starts, 5 days apart, beginning on the 1st of the month
    chunk_starts = pd.date_range(
        start=f"{year}-{month:02d}-01",
        periods=6,
        freq="5D",
    )

    month_frames = []
    total_chunks = len(chunk_starts)

    for i, chunk_date in enumerate(chunk_starts, start=1):
        date_str = chunk_date.strftime("%Y-%m-%d")
        month_name = "October" if month == 10 else "November"
        print(f"  Fetching {year} {month_name} chunk {i}/{total_chunks}...")

        url = f"{FIRMS_BASE}/{NASA_MAP_KEY}/{dataset}/{bbox_str}/5/{date_str}"

        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if not df.empty and len(df.columns) >= 3:
                month_frames.append(df)
        except Exception as exc:
            print(f"  ⚠  NASA API failed for {year} {month_name} chunk {i}: {exc}. Continuing...")

        time.sleep(2)

    if not month_frames:
        return None

    return pd.concat(month_frames, ignore_index=True)


def download_firms() -> pd.DataFrame:
    """Download all FIRMS data for Oct-Nov across every year in YEARS."""
    all_frames = []

    for year in YEARS:
        for month, month_name in [(10, "October"), (11, "November")]:
            try:
                df = fetch_firms_month(year, month)
                if df is None or df.empty:
                    print(f"  ⚠  No data returned for {year} {month_name}, skipping.")
                    continue

                df["year"]  = year
                df["month"] = month

                # Keep only the columns we care about (skip missing ones gracefully)
                available = [c for c in FIRE_COLS if c in df.columns]
                df = df[available]

                all_frames.append(df)
            except Exception as exc:
                print(f"  ⚠  NASA API failed for {year} {month_name}: {exc}. Continuing...")

    if not all_frames:
        print("  ⚠  No FIRMS data fetched at all — returning empty DataFrame.")
        return pd.DataFrame(columns=FIRE_COLS)

    fires_df = pd.concat(all_frames, ignore_index=True)
    return fires_df


# ===========================================================================
# PART 2 — Assign fire points to districts
# ===========================================================================

def assign_districts(fires_df: pd.DataFrame) -> pd.DataFrame:
    """Tag each fire point with the nearest district using bounding-box logic."""

    district_names  = []
    district_states = []

    for _, row in fires_df.iterrows():
        lat, lon = row["latitude"], row["longitude"]
        matched_district = None
        matched_state    = None

        for dist_name, info in DISTRICTS.items():
            if (abs(lat - info["lat"]) <= BBOX_RADIUS and
                    abs(lon - info["lon"]) <= BBOX_RADIUS):
                matched_district = dist_name
                matched_state    = info["state"]
                break   # first match wins

        district_names.append(matched_district)
        district_states.append(matched_state)

    fires_df = fires_df.copy()
    fires_df["district"] = district_names
    fires_df["state"]    = district_states

    # Drop unmatched points
    fires_df = fires_df.dropna(subset=["district"])
    return fires_df


def aggregate_fires(fires_df: pd.DataFrame) -> pd.DataFrame:
    """Roll fire points up to (district, year, month) level."""

    agg = (
        fires_df
        .assign(high_conf=lambda d: (d["confidence"].astype(str).str.lower() == "high").astype(int))
        .groupby(["district", "state", "year", "month"], sort=False)
        .agg(
            fire_count          =("latitude",   "count"),
            avg_brightness      =("bright_ti4", "mean"),
            high_confidence_count=("high_conf", "sum"),
        )
        .reset_index()
    )
    return agg


# ===========================================================================
# PART 3 — Open-Meteo weather data
# ===========================================================================

WEATHER_URL    = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS   = "temperature_2m_max,wind_speed_10m_max,precipitation_sum,relative_humidity_2m_mean"


def fetch_weather_district_year(district: str, info: dict, year: int) -> list[dict]:
    """Fetch Oct-Nov weather for one district / year and aggregate to monthly rows."""

    params = {
        "latitude":   info["lat"],
        "longitude":  info["lon"],
        "start_date": f"{year}-10-01",
        "end_date":   f"{year}-11-30",
        "daily":      WEATHER_VARS,
        "timezone":   "Asia/Kolkata",
    }

    resp = requests.get(WEATHER_URL, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    daily = data.get("daily", {})
    if not daily:
        return []

    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"])
    df["month"] = df["date"].dt.month
    df["year"]  = df["date"].dt.year

    rows = []
    for month in [10, 11]:
        m_df = df[df["month"] == month]
        if m_df.empty:
            continue
        rows.append({
            "district":                    district,
            "state":                       info["state"],
            "year":                        year,
            "month":                       month,
            "temp_max_mean":               m_df["temperature_2m_max"].mean(),
            "wind_speed_max_mean":         m_df["wind_speed_10m_max"].mean(),
            "precipitation_sum_mean":      m_df["precipitation_sum"].mean(),
            "relative_humidity_mean":      m_df["relative_humidity_2m_mean"].mean(),
        })
    return rows


def download_weather() -> pd.DataFrame:
    """Loop over all districts × years and collect aggregated weather rows."""

    all_rows   = []
    total      = len(DISTRICTS)
    done_count = 0

    for district, info in DISTRICTS.items():
        for year in YEARS:
            try:
                rows = fetch_weather_district_year(district, info, year)
                all_rows.extend(rows)
            except Exception as exc:
                print(f"  ⚠  Open-Meteo failed for {district} {year}: {exc}. Continuing...")

            time.sleep(0.5)

        done_count += 1
        if done_count % 10 == 0:
            print(f"  Weather: {done_count}/{total} districts done...")

    if not all_rows:
        print("  ⚠  No weather data fetched — returning empty DataFrame.")
        return pd.DataFrame()

    weather_df = pd.DataFrame(all_rows)
    return weather_df


# ===========================================================================
# PART 4 — Mock agriculture data
# ===========================================================================

def build_agriculture_df() -> pd.DataFrame:
    """Generate realistic mock agriculture data for all 40 districts."""

    rng = np.random.default_rng(seed=42)

    rows = []
    for district, info in DISTRICTS.items():
        state = info["state"]

        if state == "Punjab":
            rice_base   = rng.integers(150_000, 400_001)
            farms_base  = rng.integers(50_000,  200_001)
        elif state == "Haryana":
            rice_base   = rng.integers(80_000,  250_001)
            farms_base  = rng.integers(40_000,  150_001)
        else:   # UP
            rice_base   = rng.integers(100_000, 500_001)
            farms_base  = rng.integers(80_000,  300_001)

        # Slight per-district noise (±5 %)
        noise_r = 1.0 + rng.uniform(-0.05, 0.05)
        noise_f = 1.0 + rng.uniform(-0.05, 0.05)

        rows.append({
            "district":      district,
            "state":         state,
            "rice_area_ha":  int(rice_base  * noise_r),
            "farm_holdings": int(farms_base * noise_f),
        })

    return pd.DataFrame(rows)


# ===========================================================================
# PART 5 — Merge everything
# ===========================================================================

def merge_all(
    fires_agg:   pd.DataFrame,
    weather_df:  pd.DataFrame,
    agri_df:     pd.DataFrame,
) -> pd.DataFrame:
    """Merge the three datasets and add a burn_risk label."""

    # --- fire + weather ---
    if fires_agg.empty and weather_df.empty:
        print("  ⚠  Both fire and weather DataFrames are empty — cannot merge.")
        return pd.DataFrame()

    if fires_agg.empty:
        merged = weather_df.copy()
        merged["fire_count"]           = 0
        merged["avg_brightness"]       = np.nan
        merged["high_confidence_count"]= 0
    elif weather_df.empty:
        merged = fires_agg.copy()
    else:
        merged = pd.merge(fires_agg, weather_df, on=["district", "state", "year", "month"], how="outer")

    # --- merge agriculture ---
    merged = pd.merge(merged, agri_df, on=["district", "state"], how="left")

    # --- drop rows with null district ---
    merged = merged.dropna(subset=["district"])

    # --- fill numeric columns with district median ---
    numeric_cols = merged.select_dtypes(include="number").columns.tolist()
    for col in numeric_cols:
        merged[col] = merged.groupby("district")[col].transform(
            lambda s: s.fillna(s.median())
        )
    # Fallback: any remaining NaN → 0
    merged[numeric_cols] = merged[numeric_cols].fillna(0)

    # --- burn_risk label ---
    if "fire_count" in merged.columns:
        p25 = merged["fire_count"].quantile(0.25)
        p75 = merged["fire_count"].quantile(0.75)

        def label(fc):
            if fc >= p75:
                return "HIGH"
            elif fc <= p25:
                return "LOW"
            return "MEDIUM"

        merged["burn_risk"] = merged["fire_count"].apply(label)
    else:
        merged["burn_risk"] = "MEDIUM"

    return merged


# ===========================================================================
# PART 6 — Save and summarise
# ===========================================================================

def save_and_summarise(master_df: pd.DataFrame) -> None:
    """Save master CSV and print a summary."""

    out_path = get_data_path("parali_master.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    master_df.to_csv(out_path, index=False)

    rows, cols = master_df.shape
    print("✅ Data collection complete!")
    print(f"📊 Shape: {rows} rows x {cols} columns")
    print("📁 Saved to data/processed/parali_master.csv")
    print("🔥 Burn risk distribution:")
    dist = master_df["burn_risk"].value_counts(normalize=True) * 100
    for label, pct in dist.items():
        print(f"   {label}: {pct:.1f}%")


# ===========================================================================
# Main
# ===========================================================================

def main():

    # -----------------------------------------------------------------------
    print("=" * 50)
    print("PART 1: Generating synthetic fire data")
    print("=" * 50)

    print("  Generating synthetic fire data based on real burn patterns...")
    fires_agg = generate_fire_data()
    print(f"  Fires shape: {fires_agg.shape}")
    print(fires_agg.head(3).to_string(index=False))

    # -----------------------------------------------------------------------
    print()
    print("=" * 50)
    print("PART 2: District assignment")
    print("=" * 50)

    print("  Synthetic data already aggregated by district — skipping point assignment.")

    # -----------------------------------------------------------------------
    print()
    print("=" * 50)
    print("PART 3: Downloading Open-Meteo weather data")
    print("=" * 50)

    weather_df = download_weather()
    print(f"  Weather shape: {weather_df.shape}")
    if not weather_df.empty:
        print(weather_df.head(3).to_string(index=False))

    # -----------------------------------------------------------------------
    print()
    print("=" * 50)
    print("PART 4: Building agriculture data")
    print("=" * 50)

    agri_df = build_agriculture_df()
    print(f"  Agriculture shape: {agri_df.shape}")
    print(agri_df.head(3).to_string(index=False))

    # -----------------------------------------------------------------------
    print()
    print("=" * 50)
    print("PART 5: Merging all datasets")
    print("=" * 50)

    master_df = merge_all(fires_agg, weather_df, agri_df)
    print(f"  Master shape: {master_df.shape}")

    # -----------------------------------------------------------------------
    print()
    print("=" * 50)
    print("PART 6: Saving and summarising")
    print("=" * 50)

    save_and_summarise(master_df)


if __name__ == "__main__":
    main()
