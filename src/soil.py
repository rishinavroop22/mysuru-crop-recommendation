"""Module 1: soil nutrient assessment.

Classes follow the Soil Health Card portal legend (soilhealth.dac.gov.in, read Dec 2026).
P and K are reported on the Soil Health Card as elemental P and K (kg/ha).
Fertilizer doses are written as P2O5 and K2O, so convert before any fertilizer maths.
"""
from dataclasses import dataclass

P_TO_P2O5 = 2.29   # 141.94 / (2 x 30.97)
K_TO_K2O = 1.20    # 94.20 / (2 x 39.10)

# (low_below, high_above) in the Soil Health Card unit
THRESHOLDS = {
    "N": (280.0, 560.0),   # kg N/ha, alkaline KMnO4 method
    "P": (10.0, 25.0),     # kg P/ha, Olsen (Bray for acidic soils)
    "K": (120.0, 280.0),   # kg K/ha, neutral normal NH4OAc
}
PH_ACIDIC_BELOW, PH_ALKALINE_ABOVE = 6.5, 7.5

# Accepted input ranges (outside = rejected as not a plausible soil test value)
VALID_RANGES = {"N": (0, 1500), "P": (0, 300), "K": (0, 2000), "pH": (3.0, 11.0)}

METHODS = {
    "N": "Available N: alkaline permanganate (Subbiah and Asija, 1956)",
    "P": "Available P: Olsen's NaHCO3 method; Bray's method for acidic soils",
    "K": "Available K: neutral normal NH4OAc extraction, flame photometer",
    "pH": "pH: 1:2.5 soil-water suspension, pH meter",
}

ADVICE = {
    ("N", "Low"): "Nitrogen is low: apply the soil-test-based N dose in splits and add FYM or compost; grow pulses in rotation.",
    ("N", "Medium"): "Nitrogen is medium: apply the recommended N dose in splits.",
    ("N", "High"): "Nitrogen is high: reduce N as per the soil test rating; avoid excess urea.",
    ("P", "Low"): "Phosphorus is low: apply the full P dose as basal (DAP or SSP) and add organic manure.",
    ("P", "Medium"): "Phosphorus is medium: apply the recommended P dose as basal.",
    ("P", "High"): "Phosphorus is high: reduce P as per the soil test rating.",
    ("K", "Low"): "Potassium is low: apply the full K dose (MOP), split for long-duration crops.",
    ("K", "Medium"): "Potassium is medium: apply the recommended K dose.",
    ("K", "High"): "Potassium is high: reduce K as per the soil test rating.",
    ("pH", "Acidic"): "Soil is acidic: apply agricultural lime as per lime requirement; prefer acid-tolerant crops.",
    ("pH", "Neutral"): "Soil pH is neutral: suitable for most crops.",
    ("pH", "Alkaline"): "Soil is alkaline: apply gypsum or organic matter if pH is above 8.5; prefer tolerant crops.",
}


MEANING = {
    "Low": "below the level the crop needs; yield will suffer unless it is supplied (full or higher dose)",
    "Medium": "enough for moderate yield; apply the normal recommended dose",
    "High": "more than the crop normally needs; reduce the dose and avoid excess",
    "Acidic": "below 6.5; some nutrients (P, Ca, Mg) become less available",
    "Neutral": "6.5-7.5; nutrients are most available, suits most crops",
    "Alkaline": "above 7.5; P, Zn and Fe become less available",
}


def overall_condition(status: dict) -> str:
    """Project summary rule (stated in the report): count Low nutrients and a non-neutral pH."""
    issues = sum(status[n] == "Low" for n in ("N", "P", "K")) + (status["pH"] != "Neutral")
    if issues == 0:
        return "Good: no nutrient is low and pH is neutral"
    if issues == 1:
        return "Fair: one item needs attention"
    return f"Needs attention: {issues} items are low or outside neutral pH"


class SoilInputError(ValueError):
    pass


def validate(values: dict) -> dict:
    """Check N, P, K, pH are present, numeric and inside plausible ranges."""
    clean = {}
    for key, (lo, hi) in VALID_RANGES.items():
        if key not in values or values[key] is None or values[key] == "":
            raise SoilInputError(f"{key} is missing.")
        try:
            v = float(values[key])
        except (TypeError, ValueError):
            raise SoilInputError(f"{key} must be a number, got {values[key]!r}.")
        if v != v or not (lo <= v <= hi):  # v != v catches NaN
            raise SoilInputError(f"{key} = {v} is outside the accepted range {lo}-{hi}.")
        clean[key] = v
    return clean


def classify_nutrient(nutrient: str, value: float) -> str:
    low_below, high_above = THRESHOLDS[nutrient]
    if value < low_below:
        return "Low"
    if value <= high_above:
        return "Medium"
    return "High"


def classify_ph(ph: float) -> str:
    if ph < PH_ACIDIC_BELOW:
        return "Acidic"
    if ph <= PH_ALKALINE_ABOVE:
        return "Neutral"
    return "Alkaline"


@dataclass
class SoilReport:
    values: dict
    status: dict
    oxides: dict
    deficiencies: list
    excesses: list
    advice: list
    overall: str = ""


def assess(values: dict) -> SoilReport:
    v = validate(values)
    status = {n: classify_nutrient(n, v[n]) for n in ("N", "P", "K")}
    status["pH"] = classify_ph(v["pH"])
    oxides = {"P2O5": round(v["P"] * P_TO_P2O5, 1), "K2O": round(v["K"] * K_TO_K2O, 1)}
    deficiencies = [n for n in ("N", "P", "K") if status[n] == "Low"]
    excesses = [n for n in ("N", "P", "K") if status[n] == "High"]
    advice = [ADVICE[(k, s)] for k, s in status.items()]
    return SoilReport(v, status, oxides, deficiencies, excesses, advice, overall_condition(status))
