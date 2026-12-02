"""Streamlit app: Soil Nutrition-Based Crop and Fertilizer Recommendation System (Mysuru District).

Run:  streamlit run app.py
The trained model is loaded from models/ (never retrained at start-up).
"""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src import fertilizer, recommender, soil
from src.config import PROCESSED, REPORTS, UNITS

st.set_page_config(page_title="Mysuru Crop & Fertilizer Recommender", page_icon="🌾", layout="wide")

SECTIONS = ["Home", "Soil assessment", "Crop recommendation", "Fertilizer recommendation",
            "Confidence and reliability", "SHAP explanation", "LIME explanation", "Final summary"]


@st.cache_data
def weather_defaults():
    w = pd.read_csv(PROCESSED / "mysuru_seasonal_weather.csv")
    return w.groupby(["point", "season"])[["temperature", "humidity", "rainfall"]].median().round(1)


@st.cache_resource
def model_bundle():
    return recommender.load()


try:
    model, meta, _ = model_bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# ---------------- Sidebar: one shared input form ----------------
st.sidebar.title("🌾 Mysuru Recommender")
section = st.sidebar.radio("Section", SECTIONS)
st.sidebar.markdown("---")
st.sidebar.subheader("Soil test (Soil Health Card)")
N = st.sidebar.number_input("Nitrogen, N (kg N/ha)", 0.0, 1500.0, 188.0, 1.0)
P = st.sidebar.number_input("Phosphorus, P (kg P/ha)", 0.0, 300.0, 41.0, 1.0,
                            help="As printed on the Soil Health Card: elemental P, not P2O5.")
K = st.sidebar.number_input("Potassium, K (kg K/ha)", 0.0, 2000.0, 143.0, 1.0,
                            help="As printed on the Soil Health Card: elemental K, not K2O.")
pH = st.sidebar.number_input("Soil pH", 3.0, 11.0, 7.0, 0.01)
st.sidebar.subheader("Season and weather")
season = st.sidebar.selectbox("Season", meta["categories"]["season"],
                              index=meta["categories"]["season"].index("Kharif"))
zone = st.sidebar.selectbox("Area", ["mysuru_zone6", "hunsur_zone7"],
                            format_func=lambda z: {"mysuru_zone6": "Zone 6 - Southern Dry (Mysuru, T.N.Pura, Nanjangud, K.R.Nagar)",
                                                   "hunsur_zone7": "Zone 7 - Southern Transition (Hunsur, H.D.Kote, Periyapatna)"}[z])
wd = weather_defaults().loc[(zone, season)]
st.sidebar.caption("Defaults: NASA POWER 2000-2024 median for this season and area. Edit if you have local data.")
temperature = st.sidebar.number_input(f"Temperature ({UNITS['temperature']})", 5.0, 45.0, float(wd.temperature), 0.1)
humidity = st.sidebar.number_input(f"Humidity ({UNITS['humidity']})", 10.0, 100.0, float(wd.humidity), 0.5)
rainfall = st.sidebar.number_input(f"Rainfall ({UNITS['rainfall']})", 0.0, 5000.0, float(wd.rainfall), 5.0)
irrigation = st.sidebar.selectbox("Irrigation", ["Irrigated", "Rainfed"], index=1)
st.sidebar.subheader("Field")
area_ha = st.sidebar.number_input("Land area (ha)", 0.01, 1000.0, 1.0, 0.1)

inputs = dict(N=N, P=P, K=K, pH=pH, temperature=temperature, humidity=humidity, rainfall=rainfall,
              season=season, irrigation=irrigation)

try:
    soil_report = soil.assess(inputs)
except soil.SoilInputError as e:
    st.error(f"Input error: {e}")
    st.stop()
crop_result = recommender.recommend_crop(inputs)
classes = list(model.classes_)
crop_choice = st.session_state.get("crop_choice", crop_result.top[0][0])
if crop_choice not in classes:
    crop_choice = crop_result.top[0][0]

STATUS_COLOR = {"Low": "🔴", "Medium": "🟡", "High": "🟢", "Acidic": "🟠", "Neutral": "🟢", "Alkaline": "🔵"}
BAND_COLOR = {"High": "🟢", "Moderate": "🟡", "Uncertain": "🔴"}


def plan_for(crop):
    rdf, _, stcr = fertilizer.tables()
    row = rdf.loc[crop]
    kwargs = {"zone": zone}
    eq = stcr[(stcr.crop == crop) & (stcr.zone == zone)]
    if len(eq):
        lo, hi = float(eq.target_min_q_ha.min()), float(eq.target_max_q_ha.max())
        kwargs["target_yield_q_ha"] = st.slider(f"Target yield (q/ha) for the STCR equation ({lo:g}-{hi:g})",
                                                lo, hi, min(45.0, hi), 1.0)
    elif len(stcr[stcr.crop == crop]):
        st.info(f"STCR equations for {crop} exist only for "
                f"{', '.join(sorted(stcr[stcr.crop == crop].zone.unique()))}; this area uses the rating-chart method.")
    if row.basis != "per_ha":
        c1, c2, c3 = st.columns(3)
        kwargs["row_spacing_m"] = c1.number_input("Row spacing (m)", 0.5, 20.0, float(row.row_spacing_m), 0.1)
        kwargs["plant_spacing_m"] = c2.number_input("Plant spacing (m)", 0.5, 20.0, float(row.plant_spacing_m), 0.1)
        if isinstance(row.age_rule, str):
            kwargs["age_years"] = c3.number_input("Plant age (years)", 1, 100, 5)
    p_source = st.radio("Phosphorus source", ["DAP", "SSP"], horizontal=True)
    st.session_state["fert_settings"] = (crop, dict(kwargs, p_source=p_source))
    return fertilizer.recommend(crop, {k: inputs[k] for k in ("N", "P", "K", "pH")},
                                area_ha=area_ha, p_source=p_source, **kwargs)


def summary_plan(crop):
    """Same settings as the Fertilizer page when it was opened for this crop; otherwise stated defaults."""
    saved_crop, kw = st.session_state.get("fert_settings", (None, {}))
    if saved_crop == crop:
        return fertilizer.recommend(crop, {k: inputs[k] for k in ("N", "P", "K", "pH")}, area_ha=area_ha, **kw), True
    rdf, _, stcr = fertilizer.tables()
    kw = {"zone": zone}
    if isinstance(rdf.loc[crop, "age_rule"], str):
        kw["age_years"] = 5
    eq = stcr[(stcr.crop == crop) & (stcr.zone == zone)]
    if len(eq):
        kw["target_yield_q_ha"] = min(45.0, float(eq.target_max_q_ha.max()))
    return fertilizer.recommend(crop, {k: inputs[k] for k in ("N", "P", "K", "pH")}, area_ha=area_ha, **kw), False


# ---------------- Sections ----------------
if section == "Home":
    st.title("Soil Nutrition-Based Crop and Fertilizer Recommendation System")
    st.subheader("Mysuru District, Karnataka")
    st.markdown("""
Enter the values from your **Soil Health Card** and the season in the sidebar. The system then:

1. **Assesses soil** N, P, K and pH using Soil Health Card ratings.
2. **Recommends crops** with a machine-learning model trained on a source-generated Mysuru dataset (24 crops).
3. **Calculates fertilizer** type, quantity and timing from the soil test (rating-chart method, nitrogen in DAP counted).
4. **Explains** each recommendation with SHAP and LIME, and shows how reliable it is.
""")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Crops covered", len(classes))
    c2.metric("Final model", meta["best_model"])
    comp = pd.read_csv(REPORTS / "model_comparison.csv").set_index("model").loc[meta["best_model"]]
    final_scores = meta.get("area_weighting", {}).get("test, crop shares weighted by sqrt(area) | after weighting")
    if final_scores:
        c3.metric("Top-3 accuracy (test, area-weighted)", f"{final_scores['top3_accuracy']:.0%}")
        c4.metric("Agronomically suitable (test)", f"{final_scores['suitability_rate']:.0%}")
    else:
        c3.metric("Top-3 accuracy (test)", f"{comp.test_top3_accuracy:.0%}")
        c4.metric("Agronomically suitable (test)", f"{comp.test_suitability_rate:.0%}")
    st.info("Training data is **generated from documented sources** (86 real Soil Health Card samples from "
            "Mysuru, NASA POWER weather 2000-2024, crop requirements from agricultural references). "
            "It is not field-recorded crop data. Recommendations are advisory; confirm with the local "
            "Raitha Samparka Kendra / agriculture officer.")

elif section == "Soil assessment":
    st.header("1. Soil nutrient assessment")
    cols = st.columns(4)
    for col, key in zip(cols, ["N", "P", "K", "pH"]):
        unit = UNITS[key]
        col.metric(f"{key} {('(' + unit + ')') if unit else ''}", f"{soil_report.values[key]:g}",
                   f"{STATUS_COLOR[soil_report.status[key]]} {soil_report.status[key]}", delta_color="off")
    st.caption(f"Same values as fertilizer oxides: P2O5 = {soil_report.oxides['P2O5']} kg/ha (P x 2.29), "
               f"K2O = {soil_report.oxides['K2O']} kg/ha (K x 1.20).")
    st.markdown(f"**Overall soil condition:** {soil_report.overall}")
    with st.expander("What Low / Medium / High and the pH classes mean"):
        for k, v in soil.MEANING.items():
            st.markdown(f"- **{k}**: {v}")
    st.subheader("Deficiencies and excesses")
    st.write("Deficient: " + (", ".join(soil_report.deficiencies) or "none") +
             " | Excess: " + (", ".join(soil_report.excesses) or "none"))
    st.subheader("Advice")
    for a in soil_report.advice:
        st.markdown(f"- {a}")
    with st.expander("Rating thresholds and testing methods"):
        st.table(pd.DataFrame([
            {"Nutrient": "N (kg N/ha)", "Low": "< 280", "Medium": "280-560", "High": "> 560", "Method": soil.METHODS["N"]},
            {"Nutrient": "P (kg P/ha)", "Low": "< 10", "Medium": "10-25", "High": "> 25", "Method": soil.METHODS["P"]},
            {"Nutrient": "K (kg K/ha)", "Low": "< 120", "Medium": "120-280", "High": "> 280", "Method": soil.METHODS["K"]},
            {"Nutrient": "pH", "Low": "< 6.5 acidic", "Medium": "6.5-7.5 neutral", "High": "> 7.5 alkaline", "Method": soil.METHODS["pH"]},
        ]))
        st.caption("Thresholds: Soil Health Card portal legend (soilhealth.dac.gov.in).")

elif section == "Crop recommendation":
    st.header("2. Crop recommendation")
    top = pd.DataFrame(crop_result.top, columns=["Crop", "Probability"])
    c1, c2 = st.columns([1, 1])
    c1.success(f"Recommended crop: **{top.Crop[0]}**")
    c1.dataframe(top.assign(Probability=top.Probability.map("{:.1%}".format)), hide_index=True)
    c2.plotly_chart(px.bar(top, x="Crop", y="Probability", range_y=[0, 1], title="Top 3 crops"), use_container_width=True)
    st.selectbox("Crop to use for fertilizer and explanations", classes, index=classes.index(crop_choice), key="crop_choice")
    st.subheader("Model comparison")
    comp = pd.read_csv(REPORTS / "model_comparison.csv")
    st.dataframe(comp.drop(columns=["best_params"]), hide_index=True)
    st.caption("Exact-match accuracy is limited because a given Mysuru soil and season suit several crops "
               "(on average 8 of the 24). Top-3 accuracy and the agronomic suitability rate (the predicted crop's "
               "requirements are met by the input) are reported alongside it. Random guessing would give "
               f"{meta['baseline_random_accuracy']:.1%}.")
    aw = meta.get("area_weighting")
    if aw:
        st.info(f"**Area weighting.** The table compares the five classifiers before weighting. The final model then "
                f"multiplies each crop's probability by (its Mysuru district area) ^ {aw['alpha']:g}, so crops that "
                "are rare in Mysuru (e.g. onion, 17 ha) are not recommended as often as major ones. On the 86 real "
                "Mysuru soil samples this raised the share of recommended crops actually grown in the sample's taluk "
                "from 76 % to 83 % (see the testing report).")
    st.image(str(REPORTS / "model_comparison.png"))
    ev = REPORTS / "evaluation"
    if (ev / "A_ranking_metrics_test.csv").exists():
        with st.expander("Extended evaluation of the final model (ranking, error bars, per crop)"):
            st.markdown("**Ranking and suitability, with 95 % bootstrap intervals (test set)**")
            st.dataframe(pd.read_csv(ev / "A_ranking_metrics_test.csv"), hide_index=True)
            st.image(str(ev / "A_topk_curve.png"))
            st.markdown("**Five models: cross-validation spread and paired difference from the best (top-3, test set)**")
            st.dataframe(pd.read_csv(ev / "B_model_comparison_ci.csv"), hide_index=True)
            st.markdown("**Per crop (test set)**")
            st.dataframe(pd.read_csv(ev / "D_per_crop_metrics.csv"), hide_index=True)
            st.image(str(ev / "D_confusion_by_crop_type.png"))
            st.markdown("**Real Mysuru samples: agreement with taluk crop areas**")
            st.dataframe(pd.read_csv(ev / "F_real_samples_graded.csv"), hide_index=True)
    with st.expander("Confusion matrices (test set)"):
        for name in comp.model:
            st.image(str(REPORTS / f"confusion_{name.lower().replace(' ', '_')}.png"), caption=name)

elif section == "Fertilizer recommendation":
    st.header(f"3. Fertilizer recommendation - {crop_choice}")
    st.caption("Change the crop in 'Crop recommendation'.")
    plan = plan_for(crop_choice)
    st.subheader(f"Nutrients required ({plan.unit})")
    st.dataframe(pd.DataFrame([{"Nutrient": k, "Required": v, "How calculated": plan.methods[k]}
                               for k, v in plan.nutrients.items()]), hide_index=True)
    st.subheader(f"Fertilizer products ({plan.unit}) and total for your field (kg)")
    st.dataframe(pd.DataFrame([{"Product": k, f"Dose ({plan.unit})": v, "Total for field (kg)": plan.totals_kg[k],
                                "Why": plan.reasons[k]} for k, v in plan.products.items()]), hide_index=True)
    if plan.verified.startswith("pending"):
        st.warning(f"The base dose for {crop_choice} is provisional: it has not been confirmed in a Karnataka "
                   "source. Check it with the agriculture or horticulture officer before use.")
    elif plan.verified.startswith("partial"):
        st.info(f"The base dose for {crop_choice} is partly supported (see the source note below).")
    st.caption("DAP 18-46-0 is applied first; its nitrogen is subtracted before urea (46 % N). MOP = 60 % K2O, SSP = 16 % P2O5.")
    st.subheader(f"Application schedule by crop stage ({plan.unit})")
    st.dataframe(pd.DataFrame(plan.schedule).fillna(0), hide_index=True)
    st.subheader("How to apply")
    for a in plan.application:
        st.markdown(f"- {a}")
    st.markdown(f"**Organic manure:** {plan.fym}")
    for a in plan.amendments:
        st.warning(a)
    for n in plan.notes:
        st.info(n)
    st.caption(fertilizer.RATING_SOURCE + ". STCR targeted-yield equations are used where available "
               "(currently ragi, Zone 7: AICRP-STCR, UAS Bangalore).")

elif section == "Confidence and reliability":
    st.header("5. Prediction confidence and reliability")
    c1, c2 = st.columns(2)
    c1.metric("Confidence (top crop)", f"{crop_result.confidence:.1%}")
    c2.metric("Reliability band", f"{BAND_COLOR[crop_result.band]} {crop_result.band}")
    for w in crop_result.warnings:
        st.warning(w)
    if crop_result.band == "Uncertain":
        st.error("This recommendation is uncertain. Treat the top three as options and consult the agriculture officer.")
    thr = meta["thresholds_used"]
    fmt = lambda v: f"from **{v:.2f}**" if v is not None else "**not reached** (no confidence level met the target, so the model never claims this band)"
    st.markdown(f"""
**How the bands were set.** {meta['threshold_rule']}.
High {fmt(thr.get('High'))}; Moderate {fmt(thr.get('Moderate'))}; otherwise Uncertain.
**Calibration:** {meta['calibration_decision']}.
""")
    st.dataframe(pd.DataFrame(meta["band_check_test"]).T.rename_axis("Band (test set check)"))
    ev = REPORTS / "evaluation"
    if (ev / "C_calibration_final_model.csv").exists():
        st.subheader("Calibration of the final model (the confidence shown above)")
        st.dataframe(pd.read_csv(ev / "C_calibration_final_model.csv"), hide_index=True)
        c1, c2 = st.columns(2)
        c1.image(str(ev / "C_reliability_final_model.png"))
        c2.image(str(ev / "C_risk_coverage.png"))
        st.caption("Risk-coverage: accuracy when the app keeps only its most confident predictions. "
                   "The dotted lines are the High and Moderate cut-offs.")
    with st.expander("Calibration of the classifier before area weighting (training-time check)"):
        st.dataframe(pd.DataFrame(meta["calibration"]).T.rename_axis("Calibration metric"))
        c1, c2 = st.columns(2)
        c1.image(str(REPORTS / "reliability_diagram.png"))
        c2.image(str(REPORTS / "accuracy_vs_confidence.png"))

elif section == "SHAP explanation":
    st.header(f"4a. SHAP explanation - why {crop_choice}?")
    with st.spinner("Computing SHAP values..."):
        sh = recommender.shap_explanation(inputs, crop_choice)
    fig = px.bar(sh.iloc[::-1], x="shap", y="feature", orientation="h",
                 color=sh.iloc[::-1].shap > 0, color_discrete_map={True: "#2e7d32", False: "#c62828"},
                 labels={"shap": f"Effect on probability of {crop_choice}", "feature": ""})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Green pushes the prediction towards this crop, red pushes away. Values from a SHAP permutation "
               "explainer on the saved final model.")
    if st.checkbox("Show global feature importance (takes ~30 s)"):
        with st.spinner("Computing global SHAP importance..."):
            g = recommender.shap_global()
        st.plotly_chart(px.bar(g.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h",
                               title="Mean |SHAP| across a sample of training records"), use_container_width=True)

elif section == "LIME explanation":
    st.header(f"4b. LIME explanation - why {crop_choice}?")
    with st.spinner("Computing LIME explanation..."):
        lm = recommender.lime_explanation(inputs, crop_choice)
    fig = px.bar(lm.iloc[::-1], x="weight", y="condition", orientation="h",
                 color=lm.iloc[::-1].weight > 0, color_discrete_map={True: "#2e7d32", False: "#c62828"})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("LIME fits a simple local model around this one input. Each bar is a condition and how much it "
               "raised (green) or lowered (red) the probability of this crop.")

elif section == "Final summary":
    st.header("Final summary")
    plan, from_page = summary_plan(crop_choice)
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Soil**\n\n" + "\n".join(f"- {k}: {soil_report.values[k]:g} ({v})" for k, v in soil_report.status.items())
                + f"\n\n{soil_report.overall}")
    c2.markdown("**Crops**\n\n" + "\n".join(f"- {c}: {p:.0%}" for c, p in crop_result.top) +
                f"\n\nReliability: {BAND_COLOR[crop_result.band]} {crop_result.band}")
    c3.markdown(f"**Fertilizer for {crop_choice} ({plan.unit})**\n\n" +
                "\n".join(f"- {k}: {v} (field total {plan.totals_kg[k]} kg)" for k, v in plan.products.items()) +
                f"\n- Organic manure: {plan.fym}")
    if not from_page:
        st.caption("Fertilizer here uses default settings (DAP; default spacing and a 5-year-old plant for perennials; "
                   "target 45 q/ha where an STCR equation applies). Open 'Fertilizer recommendation' to set them; "
                   "this summary then uses the same settings.")
    if plan.verified.startswith("pending"):
        st.warning(f"The {crop_choice} base dose is provisional (not confirmed in a Karnataka source).")
    summary = {"inputs": inputs, "soil_status": soil_report.status, "top_crops": crop_result.top,
               "confidence": crop_result.confidence, "reliability": crop_result.band,
               "fertilizer_crop": crop_choice, "nutrients": plan.nutrients, "products": plan.products,
               "field_totals_kg": plan.totals_kg, "schedule": plan.schedule, "notes": plan.notes}
    st.download_button("Download summary (JSON)", json.dumps(summary, indent=2, default=str),
                       file_name="recommendation_summary.json")
