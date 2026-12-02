"""Paths and fixed settings shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
REFERENCE = DATA / "reference"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42  # fixed seed: the dataset and models can be rebuilt exactly

# NASA POWER points used for weather (Mysuru district has two agro-climatic zones)
WEATHER_POINTS = {
    "mysuru_zone6": "Southern Dry Zone (Zone 6), Mysuru 12.30N 76.64E",
    "hunsur_zone7": "Southern Transition Zone (Zone 7), Hunsur 12.31N 76.29E",
}

# Seasons used in Mysuru (months, 1 = January)
SEASONS = {
    "Kharif": [6, 7, 8, 9],
    "Rabi": [10, 11, 12, 1],
    "Summer": [2, 3, 4, 5],
    "Whole year": list(range(1, 13)),  # perennial and long-duration crops
}

NUMERIC_FEATURES = ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]
CATEGORICAL_FEATURES = ["season", "irrigation"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "crop"

# Units shown everywhere in the app and reports
UNITS = {
    "N": "kg N/ha", "P": "kg P/ha", "K": "kg K/ha", "pH": "",
    "temperature": "deg C (season mean)", "humidity": "% (season mean)",
    "rainfall": "mm (season total)",
}
