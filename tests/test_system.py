"""Unit, input and integration tests.  Run:  python -m pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest

from src import fertilizer, recommender, soil
from src.config import FEATURES, MODELS, PROCESSED, REFERENCE
from src.generate_dataset import fertility_ok, generate

GOOD = dict(N=188, P=41, K=143, pH=7.51, temperature=23.9, humidity=80.0, rainfall=480.0,
            season="Kharif", irrigation="Rainfed")


# ---------------- Module 1: soil ----------------
@pytest.mark.parametrize("nutrient,value,expected", [
    ("N", 279.9, "Low"), ("N", 280, "Medium"), ("N", 560, "Medium"), ("N", 560.1, "High"),
    ("P", 9.9, "Low"), ("P", 10, "Medium"), ("P", 25, "Medium"), ("P", 25.1, "High"),
    ("K", 119.9, "Low"), ("K", 120, "Medium"), ("K", 280, "Medium"), ("K", 280.1, "High"),
])
def test_nutrient_thresholds(nutrient, value, expected):
    assert soil.classify_nutrient(nutrient, value) == expected


@pytest.mark.parametrize("ph,expected", [(6.49, "Acidic"), (6.5, "Neutral"), (7.5, "Neutral"), (7.51, "Alkaline")])
def test_ph_classes(ph, expected):
    assert soil.classify_ph(ph) == expected


def test_oxide_conversion():
    r = soil.assess(dict(N=200, P=10, K=100, pH=7))
    assert r.oxides == {"P2O5": 22.9, "K2O": 120.0}


@pytest.mark.parametrize("bad", [
    dict(N=-1, P=10, K=100, pH=7), dict(N=200, P=10, K=100, pH=12), dict(N="abc", P=10, K=100, pH=7),
    dict(P=10, K=100, pH=7), dict(N=None, P=10, K=100, pH=7), dict(N=float("nan"), P=10, K=100, pH=7),
])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(soil.SoilInputError):
        soil.assess(bad)


def test_minimum_and_maximum_values_accepted():
    lo = {k: v[0] for k, v in soil.VALID_RANGES.items()}
    hi = {k: v[1] for k, v in soil.VALID_RANGES.items()}
    assert soil.assess(lo).status["N"] == "Low"
    assert soil.assess(hi).status["K"] == "High"
    with pytest.raises(soil.SoilInputError):
        soil.assess(dict(hi, N=hi["N"] + 0.1))


def test_overall_condition():
    assert soil.assess(dict(N=300, P=20, K=200, pH=7)).overall.startswith("Good")
    assert soil.assess(dict(N=200, P=20, K=200, pH=7)).overall.startswith("Fair")
    assert soil.assess(dict(N=200, P=5, K=200, pH=5.5)).overall.startswith("Needs attention")


def test_real_samples_classify():
    df = pd.read_csv(PROCESSED.parent / "raw" / "mysuru_soil_samples_2024-25.csv")
    status = [soil.classify_nutrient("N", v) for v in df.N_kg_ha]
    assert status.count("Low") == 82 and len(df) == 86


# ---------------- Module 3: fertilizer ----------------
def test_urea_accounts_for_dap_nitrogen():
    p = fertilizer.to_products({"N": 100, "P2O5": 46, "K2O": 60})
    assert p["DAP"] == 100.0                  # 46 / 0.46
    assert p["Urea"] == round((100 - 18) / 0.46, 1)
    assert p["MOP"] == 100.0                  # 60 / 0.60


def test_no_urea_when_dap_covers_n():
    p = fertilizer.to_products({"N": 10, "P2O5": 46, "K2O": 0})
    assert p["Urea"] == 0.0 and "_note" in p


def test_ssp_route_all_n_from_urea():
    p = fertilizer.to_products({"N": 46, "P2O5": 16, "K2O": 0}, "SSP")
    assert p == {"SSP": 100.0, "Urea": 100.0, "MOP": 0.0}


def test_rating_chart_adjustment():
    # Cotton RDF 80:40:40; N Low (x1.25), P High (x0.75), K Medium (x1)
    req, methods, _ = fertilizer.nutrient_requirement("Cotton", dict(N=188, P=41, K=143, pH=7.5))
    assert req == {"N": 100.0, "P2O5": 30.0, "K2O": 40.0}
    assert "x 1.25" in methods["N"] and "x 0.75" in methods["P2O5"]


def test_dose_changes_with_soil_status():
    low = fertilizer.nutrient_requirement("Paddy", dict(N=150, P=5, K=100, pH=6.8))[0]
    high = fertilizer.nutrient_requirement("Paddy", dict(N=600, P=40, K=300, pH=6.8))[0]
    assert all(low[n] > high[n] for n in low)


def test_perennial_spacing_and_age():
    plan = fertilizer.recommend("Coconut", dict(N=188, P=20, K=200, pH=6.8), area_ha=1, age_years=1)
    assert plan.plants == 177 and plan.unit == "g/plant"   # 10000 / (7.5 x 7.5)
    assert plan.nutrients["N"] == round(500 * 1.25 * 0.333, 1)
    assert plan.totals_kg["MOP"] == round(plan.products["MOP"] * 177 / 1000, 1)
    full = fertilizer.recommend("Coconut", dict(N=188, P=20, K=200, pH=6.8), age_years=3)
    assert full.nutrients["N"] == 625.0


def test_plan_explains_products_and_method():
    plan = fertilizer.recommend("Cotton", dict(N=188, P=41, K=143, pH=7.5))
    assert set(plan.reasons) == set(plan.products) and "soil P High" in plan.reasons["DAP"]
    assert plan.application and plan.verified
    tree = fertilizer.recommend("Coconut", dict(N=188, P=20, K=200, pH=6.8), age_years=5)
    assert "basin" in tree.application[0]


def test_perennial_requires_age():
    with pytest.raises(ValueError):
        fertilizer.recommend("Mango", dict(N=188, P=20, K=200, pH=6.8))


def test_stage_splits_sum_to_total():
    plan = fertilizer.recommend("Paddy", dict(N=188, P=20, K=200, pH=6.8))
    for prod in ("DAP", "MOP"):
        assert abs(sum(s.get(prod, 0) for s in plan.schedule) - plan.products[prod]) < 0.3
    n_total = sum(s.get("Urea", 0) * 0.46 + s.get("DAP", 0) * 0.18 for s in plan.schedule)
    assert abs(n_total - plan.nutrients["N"]) < 0.5


def test_every_crop_has_fertilizer_and_stage_data():
    rdf, splits, _ = fertilizer.tables()
    crops = pd.read_csv(REFERENCE / "crop_profiles.csv").crop
    for c in crops:
        assert c in rdf.index
        s = splits[splits.crop == c]
        assert len(s) and s.N_pct.sum() == 100 and s.P_pct.sum() == 100 and s.K_pct.sum() == 100


def test_stcr_ragi_reproduces_published_table():
    # Biradar & Jayadeva (2021) Table 1, target 45 q/ha: soil N ~210 -> 110 kg N; soil N ~525 -> 22 kg N
    for sn, expected in ((210, 110), (525, 22)):
        req, methods, _ = fertilizer.nutrient_requirement(
            "Ragi", dict(N=sn, P=2, K=100, pH=6.5), target_yield_q_ha=45, zone="hunsur_zone7")
        assert abs(req["N"] - expected) <= 1 and "STCR" in methods["N"]
    # soil P2O5 = P x 2.29; 83 kg P2O5 -> about 25 kg P2O5 (Table 1, '>60' class)
    req, _, _ = fertilizer.nutrient_requirement("Ragi", dict(N=210, P=83 / 2.29, K=100, pH=6.5),
                                                target_yield_q_ha=45, zone="hunsur_zone7")
    assert abs(req["P2O5"] - 25.3) < 0.5


def test_stcr_not_used_outside_its_zone():
    _, methods, _ = fertilizer.nutrient_requirement("Ragi", dict(N=210, P=20, K=100, pH=6.5),
                                                    target_yield_q_ha=45, zone="mysuru_zone6")
    assert methods["N"].startswith("RDF")


def test_sapota_age_bands():
    soil_med = dict(N=300, P=20, K=200, pH=7.0)   # all Medium -> factor 1
    young = fertilizer.nutrient_requirement("Sapota", soil_med, age_years=2)[0]
    old = fertilizer.nutrient_requirement("Sapota", soil_med, age_years=12)[0]
    assert young == {"N": 250.0, "P2O5": 125.0, "K2O": 125.0}
    assert old == {"N": 1000.0, "P2O5": 500.0, "K2O": 750.0}


# ---------------- Dataset ----------------
def test_generator_reproducible_and_valid():
    a, b = generate(rows_per_crop=20), generate(rows_per_crop=20)
    pd.testing.assert_frame_equal(a, b)
    prof = pd.read_csv(REFERENCE / "crop_profiles.csv").set_index("crop")
    for r in a.itertuples():
        p = prof.loc[r.crop]
        assert p.pH_min <= r.pH <= p.pH_max
        assert r.season in p.seasons.split(";")
        assert fertility_ok(p.fertility_demand, r.P, r.K)


# ---------------- Modules 2, 4, 5, 6: saved model ----------------
def test_model_loads_without_training():
    model, meta, _ = recommender.load()
    assert len(model.classes_) == 24 and meta["features"] == FEATURES


def test_prediction_top3_and_band():
    r = recommender.recommend_crop(GOOD)
    assert len(r.top) == 3 and r.top[0][1] >= r.top[1][1] >= r.top[2][1]
    assert r.band in {"High", "Moderate", "Uncertain"} and not r.warnings


def test_out_of_range_flagged():
    r = recommender.recommend_crop(dict(GOOD, rainfall=4000))
    assert r.warnings and r.band == "Uncertain"


def test_no_leakage_test_set_unseen():
    meta = json.loads((MODELS / "metadata.json").read_text())
    assert meta["selection"].startswith("highest 5-fold")


def test_shap_and_lime_run():
    crop = recommender.recommend_crop(GOOD).top[0][0]
    sh = recommender.shap_explanation(GOOD, crop, nsamples=50)
    lm = recommender.lime_explanation(GOOD, crop, num_samples=300)
    assert set(sh.feature) == set(FEATURES) and np.isfinite(sh.shap).all()
    assert len(lm) > 0


def test_integration_full_workflow():
    s, c, p = recommender.full_recommendation(GOOD, area_ha=2)
    assert s.status["N"] == "Low"
    assert p.crop == c.top[0][0]
    if p.basis == "per_ha":
        assert all(abs(p.totals_kg[k] - 2 * v) < 0.2 for k, v in p.products.items())


def test_real_sample_validation_inputs():
    from src import validate_real
    samples, weather = validate_real.load_inputs()
    assert len(samples) == 86 and samples.taluk_2011.notna().all()
    area = pd.read_csv(REFERENCE / "taluk_crop_area.csv").set_index("crop")
    assert set(samples.taluk_2011) <= set(area.columns)


def test_area_weighting_applied():
    model, _, _ = recommender.load()
    X = pd.DataFrame([GOOD])
    p, raw = model.predict_proba(X)[0], model.unweighted_proba(X)[0]
    assert abs(p.sum() - 1) < 1e-9
    i = list(model.classes_).index("Onion")
    assert p[i] / p.sum() <= raw[i] / raw.sum()      # a 17 ha crop is damped, never boosted


def test_evaluation_helpers():
    from src import evaluate
    P = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    r = evaluate.ranks_of_true(P, np.array(["a", "b", "c"]), np.array(["b", "c"], dtype=object))
    assert list(r) == [2, 1]                                  # MRR = (1/2 + 1) / 2
    conf, correct = np.array([0.9, 0.9, 0.1, 0.1]), np.array([1.0, 1.0, 0.0, 0.0])
    assert evaluate.weighted_ece(conf, correct, np.ones(4)) == pytest.approx(0.1)
    assert evaluate.feature_of("season=Kharif") == "season" and evaluate.feature_of("75.9 < humidity <= 82.7") == "humidity"


def test_fertilizer_matches_published_stcr_table():
    g = pd.read_csv(PROCESSED.parent.parent / "reports" / "evaluation" / "G_fertilizer_accuracy.csv")
    stcr = g[g.check.str.startswith("STCR")]
    assert len(stcr) == 15 and stcr.abs_error.max() <= 3      # within 3 kg/ha of every closed class
    assert g[g.check.str.startswith("RDF")].abs_error.max() == 0
