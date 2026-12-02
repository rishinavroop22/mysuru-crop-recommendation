"""Independent check on REAL Mysuru soil samples (plan Section 7, requirement 12).

For each of the 86 Soil Health Card samples (2024-25) and each season/irrigation scenario, the saved model
recommends three crops. A recommendation counts as locally realistic if that crop is grown on at least
MIN_HA hectares in the sample's taluk (PMKSY District Irrigation Plan, Mysuru, taluk tables).
These samples were never labelled with a crop, and taluk data are never used in training.
Run:  python -m src.validate_real
"""
import numpy as np
import pandas as pd

from .config import PROCESSED, REFERENCE, REPORTS, SEED
from . import recommender

MIN_HA = 100
SCENARIOS = [("Kharif", "Rainfed"), ("Kharif", "Irrigated"), ("Rabi", "Irrigated"),
             ("Summer", "Irrigated"), ("Whole year", "Irrigated")]


def load_inputs():
    s = pd.read_csv(PROCESSED.parent / "raw" / "mysuru_soil_samples_2024-25.csv")
    s = s[~s.duplicate.astype(str).str.lower().eq("true")]
    t = pd.read_csv(REFERENCE / "sample_taluks.csv")
    s = s.merge(t, on="village", how="left")
    assert s.taluk_2011.notna().all(), "every sample needs a taluk"
    w = pd.read_csv(PROCESSED / "mysuru_seasonal_weather.csv")
    weather = w.groupby(["point", "season"])[["temperature", "humidity", "rainfall"]].median()
    return s, weather


def grown(area: pd.DataFrame, crop: str, taluk: str):
    """True / False if the taluk table has the crop, None if only a district total exists."""
    if crop not in area.index:
        return None
    return bool(area.loc[crop, taluk] >= MIN_HA)


def run():
    samples, weather = load_inputs()
    area = pd.read_csv(REFERENCE / "taluk_crop_area.csv").set_index("crop")
    model, _, _ = recommender.load()
    classes = list(model.classes_)
    rng = np.random.default_rng(SEED)
    rows = []
    for season, irr in SCENARIOS:
        for r in samples.itertuples():
            wx = weather.loc[(r.zone_point, season)]
            x = dict(N=r.N_kg_ha, P=r.P_kg_ha, K=r.K_kg_ha, pH=r.pH, temperature=wx.temperature,
                     humidity=wx.humidity, rainfall=wx.rainfall, season=season, irrigation=irr)
            res = recommender.recommend_crop(x)
            top = [c for c, _ in res.top]
            flags = [grown(area, c, r.taluk_2011) for c in top]
            known = [f for f in flags if f is not None]
            # baseline: 3 crops drawn at random from the model's 24 classes
            rand = rng.choice(classes, size=3, replace=False)
            rflags = [grown(area, c, r.taluk_2011) for c in rand]
            rows.append(dict(sample=r.sample_no, village=r.village, taluk=r.taluk_2011, season=season,
                             irrigation=irr, top1=top[0], top2=top[1], top3=top[2], band=res.band,
                             top1_grown=flags[0], any_top3_grown=any(f is True for f in flags),
                             known_in_top3=len(known), grown_in_top3=sum(known),
                             random_any_grown=any(f is True for f in rflags),
                             random_known=sum(f is not None for f in rflags), random_grown=sum(f is True for f in rflags)))
    return pd.DataFrame(rows)


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    def block(g):
        return pd.Series({
            "cases": len(g),
            "top-3 has a crop grown in the taluk": g.any_top3_grown.mean(),
            "random 3 crops: same": g.random_any_grown.mean(),
            "top-3 crops grown in the taluk (of those with taluk data)": g.grown_in_top3.sum() / max(g.known_in_top3.sum(), 1),
            "random crops: same": g.random_grown.sum() / max(g.random_known.sum(), 1),
            "top-1 grown in the taluk (of top-1 with taluk data)": g.top1_grown.dropna().astype(bool).mean(),
        })
    out = d.groupby(["season", "irrigation"], sort=False).apply(block, include_groups=False)
    out.loc[("All scenarios", ""), :] = block(d)
    return out


def main():
    d = run()
    s = summarise(d)
    REPORTS.mkdir(exist_ok=True)
    d.to_csv(REPORTS / "real_sample_validation_cases.csv", index=False)
    s.round(3).to_csv(REPORTS / "real_sample_validation_summary.csv")
    by_taluk = d.groupby("taluk").agg(cases=("sample", "size"), top3_hit=("any_top3_grown", "mean"))
    by_taluk.round(3).to_csv(REPORTS / "real_sample_validation_by_taluk.csv")
    pd.set_option("display.width", 200)
    print(s.round(3).to_string()); print(); print(by_taluk.round(3).to_string())
    print(); print(d.groupby("season").top1.value_counts().groupby(level=0).head(4).to_string())


if __name__ == "__main__":
    main()
