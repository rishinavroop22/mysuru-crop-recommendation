"""Module 3: soil-test-based fertilizer recommendation.

Order of methods for each nutrient (the method used is always reported):
  1. STCR targeted-yield equation (UAS Bangalore, Zone 6/7) when one is in
     data/reference/stcr_equations.csv for the crop:
         FN = a * T - b * soil_test - c * FYM      (T = target yield, q/ha)
     The soil value is converted to the unit the equation was developed in.
  2. Otherwise the Package of Practices recommended dose (RDF) adjusted by the
     soil test rating-chart approach (Muhr et al., 1965; used in the Soil
     Health Card scheme): Low = RDF x 1.25, Medium = RDF, High = RDF x 0.75.
All fertilizer nutrients are oxides (P2O5, K2O); soil P and K are converted
from elemental units first (see soil.py).
"""
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from .config import REFERENCE
from .soil import K_TO_K2O, P_TO_P2O5, assess

RATING_FACTOR = {"Low": 1.25, "Medium": 1.00, "High": 0.75}
RATING_SOURCE = ("Soil test rating-chart approach (Muhr et al., 1965), as used in the "
                 "Soil Health Card scheme: Low +25%, Medium = RDF, High -25%")

# Nutrient content of fertilizer products (fraction by weight)
DAP_N, DAP_P2O5 = 0.18, 0.46
UREA_N = 0.46
MOP_K2O = 0.60
SSP_P2O5 = 0.16

SOIL_KEY = {"N": "N", "P2O5": "P", "K2O": "K"}


@lru_cache
def tables():
    rdf = pd.read_csv(REFERENCE / "fertilizer_rdf.csv").set_index("crop")
    splits = pd.read_csv(REFERENCE / "stage_splits.csv")
    stcr = pd.read_csv(REFERENCE / "stcr_equations.csv")
    return rdf, splits, stcr


def _soil_in_unit(soil: dict, unit: str) -> float:
    conv = {
        "kg_N": soil["N"],
        "kg_P": soil["P"], "kg_P2O5": soil["P"] * P_TO_P2O5,
        "kg_K": soil["K"], "kg_K2O": soil["K"] * K_TO_K2O,
    }
    if unit not in conv:
        raise ValueError(f"Unknown soil unit in STCR table: {unit}")
    return conv[unit]


def band_dose(rule, age_years):
    """Age-band doses, e.g. 'bands:1-3=250|125|125;4-6=500|250|250' -> {N, P2O5, K2O} or None."""
    if not (isinstance(rule, str) and rule.startswith("bands:")):
        return None
    if age_years is None or age_years < 1:
        raise ValueError("Plant age (years, at least 1) is needed for this crop.")
    for part in rule[len("bands:"):].split(";"):
        span, vals = part.split("=")
        lo, hi = (float(x) for x in span.split("-"))
        if lo <= age_years <= hi:
            n, p, k = (float(x) for x in vals.split("|"))
            return {"N": n, "P2O5": p, "K2O": k}
    raise ValueError(f"No dose band for plant age {age_years}")


def age_factor(rule, age_years) -> float:
    """Share of the adult dose for a perennial of the given age."""
    if not isinstance(rule, str) or not rule or rule.startswith("bands:"):
        return 1.0
    if age_years is None or age_years < 1:
        raise ValueError("Plant age (years, at least 1) is needed for this crop.")
    kind, arg = rule.split(":")
    if kind == "steps":  # e.g. 1st year 1/3, 2nd 2/3, 3rd onwards full
        steps = [float(x) for x in arg.split(";")]
        return steps[min(int(age_years), len(steps)) - 1]
    if kind == "linear":  # 1/n of the adult dose per year of age until year n
        n = float(arg)
        return min(int(age_years), n) / n
    raise ValueError(f"Unknown age rule: {rule}")


@dataclass
class FertilizerPlan:
    crop: str
    basis: str                     # per_ha, per_plant_year, per_plant_cycle
    unit: str                      # kg/ha or g/plant
    nutrients: dict                # N, P2O5, K2O required (unit above)
    methods: dict                  # how each nutrient was calculated
    soil_status: dict
    products: dict                 # product -> amount (unit above)
    totals_kg: dict                # product -> kg for the whole field
    schedule: list                 # per stage product amounts (unit above)
    fym: str
    amendments: list
    plants: int | None
    area_ha: float
    notes: list = field(default_factory=list)
    application: list = field(default_factory=list)   # how to apply
    reasons: dict = field(default_factory=dict)       # why each product
    verified: str = ""                                # dose verification status


APPLY_FIELD = [
    "Basal (at sowing or transplanting): place DAP or SSP and MOP in furrows or bands about 5 cm beside and below "
    "the seed, then cover with soil. Do not let DAP touch the seed.",
    "Top dressing: apply urea close to the plant rows when the soil is moist (after weeding), and cover it with soil "
    "or irrigate lightly. In standing-water paddy, drain the field first.",
]
APPLY_TREE = [
    "Spread the dose evenly in a circular basin around the plant (0.5 m from a young plant, up to the drip line of an "
    "adult tree), mix it into the top 10-15 cm of soil and irrigate. Apply FYM in the same basin.",
    "Apply only when the soil is moist; in rainfed gardens, apply at the start of the monsoon.",
]


def product_reasons(products: dict, status: dict) -> dict:
    why = {
        "DAP": f"Supplies the P2O5 needed (soil P {status['P']}) and part of the N; its N is counted before urea.",
        "SSP": f"Supplies the P2O5 needed (soil P {status['P']}) and also sulphur and calcium; contains no N.",
        "Urea": f"Supplies the remaining N (soil N {status['N']}).",
        "MOP": f"Supplies the K2O needed (soil K {status['K']}).",
    }
    return {k: (why[k] if v > 0 else "Not needed for this soil and crop.") for k, v in products.items()}


def nutrient_requirement(crop, soil, *, target_yield_q_ha=None, zone=None, fym_t_ha=0.0, age_years=None):
    rdf, _, stcr = tables()
    if crop not in rdf.index:
        raise KeyError(f"No fertilizer data for {crop}")
    row = rdf.loc[crop]
    status = assess(soil).status
    eqs = stcr[(stcr.crop == crop) & ((stcr.zone == zone) | (zone is None))] if len(stcr) else stcr
    factor = age_factor(row.age_rule, age_years)
    bands = band_dose(row.age_rule, age_years)
    base = bands or {n: row[n] for n in ("N", "P2O5", "K2O")}

    req, methods = {}, {}
    for nutrient in ("N", "P2O5", "K2O"):
        eq = eqs[eqs.nutrient == nutrient] if len(eqs) else eqs
        if target_yield_q_ha is not None and len(eq):
            e = eq.iloc[0]
            t = min(max(target_yield_q_ha, e.target_min_q_ha), e.target_max_q_ha)
            value = e.a_target * t - e.b_soil * _soil_in_unit(soil, e.soil_unit) - e.c_fym * fym_t_ha
            methods[nutrient] = f"STCR equation ({e.source}), target {t:g} q/ha"
        else:
            rating = status[SOIL_KEY[nutrient]]
            value = base[nutrient] * RATING_FACTOR[rating] * factor
            methods[nutrient] = f"RDF {base[nutrient]:g} x {RATING_FACTOR[rating]:g} (soil {SOIL_KEY[nutrient]} {rating})"
            if bands:
                methods[nutrient] += f" (age band for {age_years} yr)"
            if factor != 1.0:
                methods[nutrient] += f" x {factor:.2f} (plant age {age_years} yr)"
        req[nutrient] = round(float(max(value, 0.0)), 1)
    return req, methods, status


def to_products(req: dict, p_source: str = "DAP") -> dict:
    """Convert N, P2O5, K2O into fertilizer products. Nitrogen in DAP is counted before urea."""
    if p_source == "DAP":
        dap = req["P2O5"] / DAP_P2O5
        n_from_dap = dap * DAP_N
        urea = max(req["N"] - n_from_dap, 0.0) / UREA_N
        out = {"DAP": dap, "Urea": urea, "MOP": req["K2O"] / MOP_K2O}
        if n_from_dap > req["N"]:
            out["_note"] = (f"DAP supplies {n_from_dap:.1f} N, more than the {req['N']:.1f} N needed; "
                            "no urea is required. Consider SSP to avoid excess N.")
    elif p_source == "SSP":
        out = {"SSP": req["P2O5"] / SSP_P2O5, "Urea": req["N"] / UREA_N, "MOP": req["K2O"] / MOP_K2O}
    else:
        raise ValueError("p_source must be DAP or SSP")
    return {k: (round(float(v), 1) if not k.startswith("_") else v) for k, v in out.items()}


def plants_per_ha(row_m: float, plant_m: float) -> int:
    if row_m <= 0 or plant_m <= 0:
        raise ValueError("Spacing must be positive.")
    return int(10000 // (row_m * plant_m))


def recommend(crop, soil, *, area_ha=1.0, p_source="DAP", target_yield_q_ha=None, zone=None,
              age_years=None, row_spacing_m=None, plant_spacing_m=None) -> FertilizerPlan:
    if area_ha <= 0:
        raise ValueError("Area must be positive.")
    rdf, splits, _ = tables()
    row = rdf.loc[crop]
    req, methods, status = nutrient_requirement(crop, soil, target_yield_q_ha=target_yield_q_ha,
                                                zone=zone, age_years=age_years)
    products = to_products(req, p_source)
    notes = [products.pop("_note")] if "_note" in products else []

    per_plant = row.basis != "per_ha"
    plants = None
    if per_plant:
        r = row_spacing_m or row.row_spacing_m
        p = plant_spacing_m or row.plant_spacing_m
        plants = plants_per_ha(r, p) * area_ha
        plants = int(round(plants))
        unit = "g/plant"
        totals = {k: round(v * plants / 1000, 1) for k, v in products.items()}
        notes.append(f"{plants} plants at {r:g} m x {p:g} m spacing on {area_ha:g} ha.")
    else:
        unit = "kg/ha"
        totals = {k: round(v * area_ha, 1) for k, v in products.items()}

    # Stage-wise schedule: each product follows the nutrient it is applied for
    schedule = []
    for _, s in splits[splits.crop == crop].sort_values("order").iterrows():
        n_share = req["N"] * s.N_pct / 100
        p_share = req["P2O5"] * s.P_pct / 100
        k_share = req["K2O"] * s.K_pct / 100
        stage_products = to_products({"N": 0.0, "P2O5": p_share, "K2O": k_share}, p_source)
        stage_products.pop("_note", None)
        # N: DAP nitrogen applied at this stage is counted before urea
        n_dap = stage_products.get("DAP", 0) * DAP_N
        stage_products["Urea"] = round(max(n_share - n_dap, 0) / UREA_N, 1)
        schedule.append({"stage": s.stage, "timing": s.timing,
                         **{k: v for k, v in stage_products.items() if v > 0}})

    fym = f"{row.fym:g} {row.fym_unit}" if row.fym > 0 else "Not recommended for this crop"
    amendments = []
    if soil["pH"] < 5.5:
        amendments.append("Strongly acidic soil: apply agricultural lime as per the lime requirement test.")
    if soil["pH"] > 8.5:
        amendments.append("Alkaline soil (pH above 8.5): apply gypsum as per the gypsum requirement test.")
    if status["N"] == "High" or status["P"] == "High" or status["K"] == "High":
        notes.append("A nutrient is already High: its dose is reduced; do not exceed the dose shown.")
    notes.append(f"Source: {row.source}. Verification status: {row.verified}.")

    return FertilizerPlan(crop, row.basis, unit, req, methods, status, products, totals,
                          schedule, fym, amendments, plants, area_ha, notes,
                          application=APPLY_TREE if per_plant else APPLY_FIELD,
                          reasons=product_reasons(products, status), verified=str(row.verified))
