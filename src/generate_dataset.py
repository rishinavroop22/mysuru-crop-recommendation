"""Generate the crop-recommendation training dataset from documented sources.

Inputs (all in data/):
  raw/mysuru_soil_samples_2024-25.csv  86 real Soil Health Card samples (Mysuru, 2024-25)
  processed/mysuru_seasonal_weather.csv real NASA POWER seasonal weather 2000-2024
  reference/crop_profiles.csv          per-crop seasons, pH range, fertility demand,
                                       irrigation share, with sources

How one record for crop C is made:
  1. Pick one of C's seasons, a NASA POWER point (Zone 7 with C's zone7_share)
     and a year; copy that real season's temperature, humidity and rainfall.
  2. Draw a real soil sample at random and add small lab-precision noise
     (N +-5 %, P and K +-10 %, pH +-0.15). Keep it only if its pH is inside
     C's pH range and its P/K status meets C's fertility demand:
        high     -> P not Low and K not Low
        moderate -> P and K not both Low
        low      -> any soil
  3. Irrigation = "Irrigated" with probability irrigated_share, else "Rainfed".
  4. Label the record C.
Then every record is checked against all 24 profiles (overlap check).
"""
import numpy as np
import pandas as pd

from .config import FEATURES, PROCESSED, RAW, REFERENCE, SEED, TARGET
from .soil import classify_nutrient

ROWS_PER_CROP = 500
NOISE = {"N": 0.05, "P": 0.10, "K": 0.10}
PH_NOISE = 0.15


def fertility_ok(demand: str, p: float, k: float) -> bool:
    p_low = classify_nutrient("P", p) == "Low"
    k_low = classify_nutrient("K", k) == "Low"
    if demand == "high":
        return not p_low and not k_low
    if demand == "moderate":
        return not (p_low and k_low)
    return True


def fits_profile(rec: dict, prof) -> bool:
    """Would this record be a valid record for the given crop profile?"""
    return (rec["season"] in prof.seasons.split(";")
            and prof.pH_min <= rec["pH"] <= prof.pH_max
            and fertility_ok(prof.fertility_demand, rec["P"], rec["K"])
            and not (rec["irrigation"] == "Rainfed" and prof.irrigated_share >= 1.0)
            and not (rec["irrigation"] == "Irrigated" and prof.irrigated_share <= 0.0))


def generate(rows_per_crop: int = ROWS_PER_CROP, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    soil = pd.read_csv(RAW / "mysuru_soil_samples_2024-25.csv")
    soil = soil[~soil.duplicate.astype(str).str.lower().eq("true")]
    soil = soil.rename(columns={"N_kg_ha": "N", "P_kg_ha": "P", "K_kg_ha": "K"})[["N", "P", "K", "pH"]]
    weather = pd.read_csv(PROCESSED / "mysuru_seasonal_weather.csv")
    profiles = pd.read_csv(REFERENCE / "crop_profiles.csv")

    records = []
    for prof in profiles.itertuples():
        made, tries = 0, 0
        while made < rows_per_crop:
            tries += 1
            if tries > 200_000:
                raise RuntimeError(f"Profile for {prof.crop} cannot be met by Mysuru soils")
            s = soil.iloc[rng.integers(len(soil))]
            n = s.N * (1 + rng.uniform(-NOISE["N"], NOISE["N"]))
            p = s.P * (1 + rng.uniform(-NOISE["P"], NOISE["P"]))
            k = s.K * (1 + rng.uniform(-NOISE["K"], NOISE["K"]))
            ph = s.pH + rng.uniform(-PH_NOISE, PH_NOISE)
            if not (prof.pH_min <= ph <= prof.pH_max and fertility_ok(prof.fertility_demand, p, k)):
                continue
            season = rng.choice(prof.seasons.split(";"))
            point = "hunsur_zone7" if rng.random() < prof.zone7_share else "mysuru_zone6"
            options = weather[(weather.season == season) & (weather.point == point)]
            w = options.iloc[rng.integers(len(options))]
            records.append({
                "N": round(n, 1), "P": round(p, 1), "K": round(k, 1), "pH": round(ph, 2),
                "temperature": w.temperature, "humidity": w.humidity, "rainfall": w.rainfall,
                "season": season,
                "irrigation": "Irrigated" if rng.random() < prof.irrigated_share else "Rainfed",
                "crop": prof.crop, "weather_point": point, "weather_year": int(w.year),
            })
            made += 1

    df = pd.DataFrame(records)
    # Overlap check: how many crop profiles each record satisfies
    profs = list(profiles.itertuples())
    fits = [[pr.crop for pr in profs if fits_profile(r, pr)] for r in df.to_dict("records")]
    df["n_suitable_crops"] = [len(f) for f in fits]
    df["also_suitable"] = [";".join(c for c in f if c != lbl) for f, lbl in zip(fits, df.crop)]
    return df


def overlap_summary(df: pd.DataFrame) -> pd.DataFrame:
    pairs = {}
    for lbl, others in zip(df.crop, df.also_suitable):
        for o in filter(None, others.split(";")):
            pairs[(lbl, o)] = pairs.get((lbl, o), 0) + 1
    out = pd.DataFrame([{"crop": a, "also_fits": b, "records": n} for (a, b), n in pairs.items()])
    return out.sort_values(["crop", "records"], ascending=[True, False])


if __name__ == "__main__":
    df = generate()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "mysuru_crop_dataset.csv", index=False)
    overlap_summary(df).to_csv(PROCESSED / "overlap_summary.csv", index=False)
    print(f"Rows: {len(df)}  crops: {df.crop.nunique()}  features: {FEATURES} target: {TARGET}")
    print("Records that fit only their own crop:", (df.n_suitable_crops == 1).mean().round(3))
    print("Median crops each record fits:", df.n_suitable_crops.median())
