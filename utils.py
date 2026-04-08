"""
utils.py — Shared utilities for ParaliLens

Provides:
  - Consistent path helpers so every script resolves files the same way,
    regardless of where it's run from.
  - DISTRICTS dict as the single source of truth for the 40 target districts.
    Every module that needs lat/lon or state info should import from here.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_project_root() -> Path:
    """Return the absolute path to the project root directory.

    This file lives one level below root, so __file__.parent IS the root.
    Using pathlib keeps this cross-platform (no os.path hacks needed).
    """
    return Path(__file__).resolve().parent


def get_data_path(filename: str) -> Path:
    """Return the full path to a file inside data/processed/.

    Args:
        filename: e.g. "fire_features.csv"

    Returns:
        Path object — does not check whether the file exists yet.
    """
    return get_project_root() / "data" / "processed" / filename


def get_raw_path(filename: str) -> Path:
    """Return the full path to a file inside data/raw/.

    Args:
        filename: e.g. "FIRMS_Punjab_2023.csv"

    Returns:
        Path object — does not check whether the file exists yet.
    """
    return get_project_root() / "data" / "raw" / filename


def get_model_path(filename: str) -> Path:
    """Return the full path to a file inside models/.

    Args:
        filename: e.g. "burn_risk_xgb.pkl"

    Returns:
        Path object — does not check whether the file exists yet.
    """
    return get_project_root() / "models" / filename


# ---------------------------------------------------------------------------
# Districts reference dictionary
# ---------------------------------------------------------------------------

# 40 major districts across Punjab, Haryana, and Uttar Pradesh.
# Coordinates are district headquarters (approximate, WGS-84).
# Used for: feature lookup, map rendering, API queries, and result labelling.

DISTRICTS: dict[str, dict] = {

    # --- Punjab (10 districts) ---
    "Amritsar":   {"state": "Punjab",  "lat": 31.634,  "lon": 74.872},
    "Ludhiana":   {"state": "Punjab",  "lat": 30.901,  "lon": 75.857},
    "Patiala":    {"state": "Punjab",  "lat": 30.339,  "lon": 76.386},
    "Jalandhar":  {"state": "Punjab",  "lat": 31.326,  "lon": 75.576},
    "Bathinda":   {"state": "Punjab",  "lat": 30.211,  "lon": 74.944},
    "Firozpur":   {"state": "Punjab",  "lat": 30.925,  "lon": 74.608},
    "Moga":       {"state": "Punjab",  "lat": 30.818,  "lon": 75.171},
    "Sangrur":    {"state": "Punjab",  "lat": 30.245,  "lon": 75.844},
    "Fazilka":    {"state": "Punjab",  "lat": 30.402,  "lon": 74.029},
    "Gurdaspur":  {"state": "Punjab",  "lat": 32.041,  "lon": 75.406},

    # --- Haryana (10 districts) ---
    "Karnal":     {"state": "Haryana", "lat": 29.686,  "lon": 76.990},
    "Kurukshetra":{"state": "Haryana", "lat": 29.967,  "lon": 76.878},
    "Ambala":     {"state": "Haryana", "lat": 30.378,  "lon": 76.776},
    "Hisar":      {"state": "Haryana", "lat": 29.154,  "lon": 75.722},
    "Sirsa":      {"state": "Haryana", "lat": 29.533,  "lon": 75.026},
    "Fatehabad":  {"state": "Haryana", "lat": 29.514,  "lon": 75.455},
    "Jind":       {"state": "Haryana", "lat": 29.316,  "lon": 76.315},
    "Kaithal":    {"state": "Haryana", "lat": 29.801,  "lon": 76.399},
    "Panipat":    {"state": "Haryana", "lat": 29.391,  "lon": 76.970},
    "Sonipat":    {"state": "Haryana", "lat": 28.995,  "lon": 77.021},

    # --- Uttar Pradesh (20 districts) ---
    "Lucknow":       {"state": "UP", "lat": 26.850,  "lon": 80.949},
    "Kanpur":        {"state": "UP", "lat": 26.449,  "lon": 80.331},
    "Agra":          {"state": "UP", "lat": 27.176,  "lon": 78.008},
    "Varanasi":      {"state": "UP", "lat": 25.318,  "lon": 83.006},
    "Meerut":        {"state": "UP", "lat": 28.984,  "lon": 77.706},
    "Allahabad":     {"state": "UP", "lat": 25.435,  "lon": 81.846},
    "Bareilly":      {"state": "UP", "lat": 28.367,  "lon": 79.415},
    "Aligarh":       {"state": "UP", "lat": 27.882,  "lon": 78.082},
    "Moradabad":     {"state": "UP", "lat": 28.839,  "lon": 78.776},
    "Saharanpur":    {"state": "UP", "lat": 29.968,  "lon": 77.546},
    "Muzaffarnagar": {"state": "UP", "lat": 29.473,  "lon": 77.703},
    "Shahjahanpur":  {"state": "UP", "lat": 27.882,  "lon": 79.905},
    "Lakhimpur":     {"state": "UP", "lat": 27.946,  "lon": 80.779},
    "Sitapur":       {"state": "UP", "lat": 27.563,  "lon": 80.683},
    "Hardoi":        {"state": "UP", "lat": 27.395,  "lon": 80.129},
    "Unnao":         {"state": "UP", "lat": 26.547,  "lon": 80.489},
    "Rae Bareli":    {"state": "UP", "lat": 26.234,  "lon": 81.231},
    "Sultanpur":     {"state": "UP", "lat": 26.264,  "lon": 82.072},
    "Faizabad":      {"state": "UP", "lat": 26.775,  "lon": 82.147},
    "Gorakhpur":     {"state": "UP", "lat": 26.760,  "lon": 83.373},
}
