"""Modules 2, 4, 5 and 6 at run time: load the saved model (never retrain), predict,
explain (SHAP, LIME), report confidence and reliability, and integrate with soil and fertilizer."""
import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, FEATURES, MODELS, NUMERIC_FEATURES, SEED
from . import fertilizer, soil


@lru_cache
def load():
    model_path = MODELS / "final_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Saved model not found. Run `python -m src.train` once before starting the app.")
    model = joblib.load(model_path)
    meta = json.loads((MODELS / "metadata.json").read_text())
    background = pd.read_csv(MODELS / "background_sample.csv")
    return model, meta, background


def to_frame(inputs: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: inputs[f] for f in FEATURES}])


# ---- numeric encoding shared by SHAP and LIME (categories -> integer codes) ----
def _codes(meta):
    return {c: meta["categories"][c] for c in CATEGORICAL_FEATURES}


def encode(df: pd.DataFrame, meta) -> np.ndarray:
    out = df[FEATURES].copy()
    for c, cats in _codes(meta).items():
        out[c] = out[c].map({v: i for i, v in enumerate(cats)})
    return out.to_numpy(dtype=float)


def decode(arr: np.ndarray, meta) -> pd.DataFrame:
    df = pd.DataFrame(arr, columns=FEATURES)
    for c, cats in _codes(meta).items():
        idx = np.clip(np.rint(df[c]).astype(int), 0, len(cats) - 1)
        df[c] = [cats[i] for i in idx]
    return df


def proba_numeric(arr):
    model, meta, _ = load()
    return model.predict_proba(decode(np.atleast_2d(arr), meta))


@dataclass
class CropResult:
    top: list              # [(crop, probability)] top 3
    confidence: float
    band: str
    warnings: list


def band_for(conf: float, meta) -> str:
    thr = meta["thresholds_used"]
    if thr.get("High") is not None and conf >= thr["High"]:
        return "High"
    if thr.get("Moderate") is not None and conf >= thr["Moderate"]:
        return "Moderate"
    return "Uncertain"


def out_of_range(inputs: dict, meta) -> list:
    warns = []
    for f in NUMERIC_FEATURES:
        lo, hi = meta["feature_ranges"][f]
        if not (lo <= float(inputs[f]) <= hi):
            warns.append(f"{f} = {inputs[f]} is outside the training range {lo:g}-{hi:g}: low reliability.")
    for c in CATEGORICAL_FEATURES:
        if inputs[c] not in meta["categories"][c]:
            warns.append(f"{c} = {inputs[c]} was not seen in training.")
    return warns


def recommend_crop(inputs: dict) -> CropResult:
    model, meta, _ = load()
    p = model.predict_proba(to_frame(inputs))[0]
    order = np.argsort(-p)[:3]
    top = [(model.classes_[i], float(p[i])) for i in order]
    conf = top[0][1]
    warns = out_of_range(inputs, meta)
    b = band_for(conf, meta)
    if warns:
        b = "Uncertain"
    return CropResult(top, conf, b, warns)


def shap_explanation(inputs: dict, crop: str, nsamples: int = 300):
    """SHAP values (permutation explainer on the saved model) for one prediction and one crop."""
    import shap
    model, meta, background = load()
    cls = list(model.classes_).index(crop)
    f = lambda a: proba_numeric(a)[:, cls]  # noqa: E731
    explainer = shap.PermutationExplainer(f, encode(background, meta), seed=SEED)
    sv = explainer(encode(to_frame(inputs), meta), max_evals=max(nsamples, 2 * len(FEATURES) + 1))
    return pd.DataFrame({"feature": FEATURES, "value": [inputs[f_] for f_ in FEATURES],
                         "shap": sv.values[0]}).sort_values("shap", key=abs, ascending=False)


def shap_global(n: int = 60):
    """Mean |SHAP| per feature for the model's predicted crop over a sample (global importance)."""
    import shap
    model, meta, background = load()
    X = background.head(n)
    Xe = encode(X, meta)
    preds = model.predict(X)
    rows = []
    for x, pred in zip(Xe, preds):
        cls = list(model.classes_).index(pred)
        expl = shap.PermutationExplainer(lambda a: proba_numeric(a)[:, cls], Xe, seed=SEED)
        rows.append(np.abs(expl(x[None, :], max_evals=2 * len(FEATURES) + 1).values[0]))
    return pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.mean(rows, axis=0)}).sort_values(
        "mean_abs_shap", ascending=False)


def lime_explanation(inputs: dict, crop: str, num_samples: int = 2000, seed: int = SEED):
    from lime.lime_tabular import LimeTabularExplainer
    model, meta, background = load()
    cat_idx = [FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    explainer = LimeTabularExplainer(
        encode(background, meta), feature_names=FEATURES, class_names=list(model.classes_),
        categorical_features=cat_idx,
        categorical_names={i: meta["categories"][FEATURES[i]] for i in cat_idx},
        discretize_continuous=True, random_state=seed, mode="classification")
    cls = list(model.classes_).index(crop)
    exp = explainer.explain_instance(encode(to_frame(inputs), meta)[0], proba_numeric,
                                     labels=[cls], num_features=len(FEATURES), num_samples=num_samples)
    return pd.DataFrame(exp.as_list(label=cls), columns=["condition", "weight"])


def full_recommendation(inputs: dict, *, area_ha=1.0, p_source="DAP", age_years=None,
                        row_spacing_m=None, plant_spacing_m=None, crop=None):
    """Module 6: one call runs soil assessment, crop recommendation and fertilizer plan."""
    soil_report = soil.assess({k: inputs[k] for k in ("N", "P", "K", "pH")})
    crop_result = recommend_crop(inputs)
    chosen = crop or crop_result.top[0][0]
    rdf, _, _ = fertilizer.tables()
    needs_age = isinstance(rdf.loc[chosen, "age_rule"], str)
    plan = fertilizer.recommend(chosen, {k: inputs[k] for k in ("N", "P", "K", "pH")}, area_ha=area_ha,
                                p_source=p_source, age_years=(age_years or 1) if needs_age else None,
                                row_spacing_m=row_spacing_m, plant_spacing_m=plant_spacing_m)
    return soil_report, crop_result, plan
