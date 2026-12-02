"""Extended evaluation of the saved final model (no retraining of the final model).

  A  Ranking and suitability metrics on the test set: top-k curve, mean reciprocal rank, suitable@3
  B  Uncertainty: bootstrap 95 % intervals; cross-validation spread; paired model comparison
  C  Calibration of the FINAL (area-weighted) model: ECE, Brier, log loss, reliability diagram,
     risk-coverage curve
  D  Per-crop table and confusion grouped by crop type
  E  Stability: soil-test noise on the 86 real samples; LIME repeat runs; SHAP-LIME agreement
  F  Real samples, graded: NDCG@3 by taluk crop area, leave-taluk-out weights, significance vs random
  G  Fertilizer accuracy: STCR table reproduction, RDF reproduction, product arithmetic

Run:  python -m src.evaluate        (about 5 minutes; outputs in reports/evaluation/)
"""
import json
import time

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, log_loss, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import fertilizer, recommender, validate_real
from .config import FEATURES, PROCESSED, REFERENCE, REPORTS, SEED, TARGET
from .generate_dataset import fits_profile
from .prior import ALPHA
from .train import CANDIDATES, expected_calibration_error, make_pipeline, make_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = REPORTS / "evaluation"
N_BOOT = 1000
rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------- helpers
def profiles():
    prof = pd.read_csv(REFERENCE / "crop_profiles.csv").set_index("crop")
    return prof, {c: next(prof.loc[[c]].reset_index().itertuples()) for c in prof.index}


def ranks_of_true(P, classes, y):
    """1-based rank of the true crop in each probability row."""
    idx = {c: i for i, c in enumerate(classes)}
    true_p = P[np.arange(len(y)), [idx[c] for c in y]]
    return 1 + (P > true_p[:, None]).sum(axis=1)


def wmean(x, w=None):
    return float(np.average(np.asarray(x, float), weights=w))


def boot_ci(stat, n, w=None, clusters=None):
    """Percentile bootstrap. stat(idx, w_idx) -> float. clusters: resample whole groups (real samples)."""
    vals = []
    for _ in range(N_BOOT):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            groups = np.unique(clusters)
            pick = rng.choice(groups, size=len(groups), replace=True)
            idx = np.concatenate([np.flatnonzero(clusters == g) for g in pick])
        vals.append(stat(idx, None if w is None else w[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def weighted_ece(conf, correct, w, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece, tot = 0.0, w.sum()
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += w[m].sum() / tot * abs(wmean(correct[m], w[m]) - wmean(conf[m], w[m]))
    return float(ece)


def fmt_ci(v, lo, hi, pct=True):
    return f"{v:.1%} ({lo:.1%}-{hi:.1%})" if pct else f"{v:.3f} ({lo:.3f}-{hi:.3f})"


# ---------------------------------------------------------------- A, C, D: test set
def test_set_parts(model, meta, X_test, y_test, summary):
    prof, prow = profiles()
    classes = np.asarray(model.classes_)
    y = np.asarray(y_test, dtype=object)
    P = model.predict_proba(X_test)
    order = np.argsort(-P, axis=1)
    top3 = classes[order[:, :3]]
    pred = classes[order[:, 0]]
    r = ranks_of_true(P, classes, y)
    recs = X_test.to_dict("records")
    suit = np.array([[fits_profile(rec, prow[c]) for c in row] for rec, row in zip(recs, top3)], float)
    w_of = dict(zip(classes, model.weights))
    w_area = np.array([w_of[c] for c in y])

    # ---- A: ranking and suitability, with bootstrap intervals (B) ----
    rows = []
    for label, w in (("equal crop shares", None), ("records weighted by sqrt(area)", w_area)):
        metrics = {
            "Top-1 accuracy": lambda i, ww: wmean(r[i] == 1, ww),
            "Top-3 accuracy": lambda i, ww: wmean(r[i] <= 3, ww),
            "Mean reciprocal rank": lambda i, ww: wmean(1 / r[i], ww),
            "Suitable@1 (top crop fits the soil and season)": lambda i, ww: wmean(suit[i, 0], ww),
            "Suitable@3 (share of top-3 crops that fit)": lambda i, ww: wmean(suit[i].mean(1), ww),
        }
        if w is None:
            metrics["Macro F1"] = lambda i, ww: f1_score(y[i], pred[i], average="macro")
        for name, f in metrics.items():
            v = f(np.arange(len(y)), w)
            lo, hi = boot_ci(f, len(y), w)
            rows.append(dict(weighting=label, metric=name, value=round(v, 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4)))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "A_ranking_metrics_test.csv", index=False)
    summary["A"] = a

    ks = np.arange(1, 6)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, w in (("Equal crop shares", None), ("Weighted by sqrt(area)", w_area)):
        ax.plot(ks, [wmean(r <= k, w) for k in ks], marker="o", label=label)
    ax.plot(ks, ks / len(classes), "k--", label="Random guess")
    ax.set_xlabel("k (number of crops shown)"); ax.set_ylabel("True crop in top k"); ax.set_ylim(0, 1)
    ax.set_title("Top-k accuracy, final model (test set)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "A_topk_curve.png", dpi=110); plt.close(fig)

    # ---- C: calibration of the FINAL model ----
    conf = P.max(axis=1)
    correct = (pred == y).astype(float)
    onehot = (y[:, None] == classes[None, :]).astype(float)
    brier_rows = np.sum((P - onehot) ** 2, axis=1)
    c_rows = []
    for label, w in (("equal crop shares", np.ones(len(y))), ("records weighted by sqrt(area)", w_area)):
        c_rows.append(dict(weighting=label,
                           ECE=round(weighted_ece(conf, correct, w), 4),
                           Brier=round(wmean(brier_rows, w), 4),
                           log_loss=round(log_loss(y, P, labels=classes, sample_weight=w), 4),
                           mean_confidence=round(wmean(conf, w), 4),
                           top1_accuracy=round(wmean(correct, w), 4)))
    c = pd.DataFrame(c_rows)
    summary["C"] = c

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label, w in (("Equal crop shares", np.ones(len(y))), ("Weighted by sqrt(area)", w_area)):
        qs = np.quantile(conf, np.linspace(0, 1, 11))
        xs, ys = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (conf >= lo) & (conf <= hi)
            if m.any():
                xs.append(wmean(conf[m], w[m])); ys.append(wmean(correct[m], w[m]))
        ax.plot(xs, ys, marker="o", label=label)
    ax.set_xlabel("Confidence shown in the app"); ax.set_ylabel("Observed top-1 accuracy")
    ax.set_title("Reliability diagram - final area-weighted model (test set)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "C_reliability_final_model.png", dpi=110); plt.close(fig)

    # risk-coverage: keep only the most confident x % of predictions
    o = np.argsort(-conf)
    cov = np.arange(1, len(o) + 1) / len(o)
    acc1 = np.cumsum(correct[o] * w_area[o]) / np.cumsum(w_area[o])
    acc3 = np.cumsum((r[o] <= 3) * w_area[o]) / np.cumsum(w_area[o])
    aurc = float(np.trapezoid(1 - acc1, cov))
    thr = meta["thresholds_used"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(cov, acc1, label="Top-1 accuracy"); ax.plot(cov, acc3, label="Top-3 accuracy")
    for name, t in thr.items():
        if t is not None:
            x = float((conf >= t).mean())
            ax.axvline(x, color="grey", ls=":"); ax.text(x, 0.05, f" {name} cut-off", fontsize=8, rotation=90)
    ax.set_xlabel("Coverage (share of predictions kept, most confident first)")
    ax.set_ylabel("Accuracy (records weighted by sqrt(area))"); ax.set_ylim(0, 1)
    ax.set_title(f"Risk-coverage curve, final model (AURC {aurc:.3f})"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "C_risk_coverage.png", dpi=110); plt.close(fig)
    c["AURC_top1_weighted"] = round(aurc, 4)
    c.to_csv(OUT / "C_calibration_final_model.csv", index=False)

    # ---- D: per-crop table and grouped confusion ----
    p_, r_, f_, s_ = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    per = pd.DataFrame({"crop": classes, "group": [prof.loc[c, "group"] for c in classes],
                        "precision": p_.round(3), "recall": r_.round(3), "f1": f_.round(3), "support": s_,
                        "top3_recall": [round(float((r[y == c] <= 3).mean()), 3) for c in classes],
                        "times_predicted": [int((pred == c).sum()) for c in classes]})
    per = per.sort_values("f1", ascending=False)
    per.to_csv(OUT / "D_per_crop_metrics.csv", index=False)
    groups = sorted(prof.group.unique())
    gt, gp = np.array([prof.loc[c, "group"] for c in y]), np.array([prof.loc[c, "group"] for c in pred])
    M = pd.crosstab(pd.Categorical(gt, groups), pd.Categorical(gp, groups), normalize="index")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(M.values, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(groups)), groups, rotation=30, ha="right"); ax.set_yticks(range(len(groups)), groups)
    for i in range(len(groups)):
        for j in range(len(groups)):
            ax.text(j, i, f"{M.values[i, j]:.0%}", ha="center", va="center", fontsize=9)
    ax.set_xlabel("Predicted crop type"); ax.set_ylabel("True crop type")
    ax.set_title("Confusion by crop type (row %, test set)"); fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(OUT / "D_confusion_by_crop_type.png", dpi=110); plt.close(fig)
    wrong = pred != y
    summary["D"] = dict(per=per, group_accuracy=float((gt == gp).mean()),
                        errors_within_type=float((gt[wrong] == gp[wrong]).mean()),
                        group_diag={g: float(M.loc[g, g]) for g in groups})
    (OUT / "D_crop_type_summary.json").write_text(json.dumps(
        {k: v for k, v in summary["D"].items() if k != "per"}, indent=2))


# ---------------------------------------------------------------- B: model comparison
def model_comparison_parts(X_fit, y_fit, X_test, y_test, summary):
    comp = pd.read_csv(REPORTS / "model_comparison.csv")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    y = np.asarray(y_test, dtype=object)
    hits1, hits3, rows = {}, {}, []
    for rec in comp.itertuples():
        clf, _ = CANDIDATES[rec.model]
        pipe = make_pipeline(clone(clf)).set_params(**json.loads(rec.best_params))
        folds = cross_val_score(pipe, X_fit, y_fit, scoring="f1_macro", cv=cv, n_jobs=-1)
        pipe.fit(X_fit, y_fit)
        P = pipe.predict_proba(X_test)
        r = ranks_of_true(P, pipe.classes_, y)
        hits1[rec.model], hits3[rec.model] = (r == 1).astype(float), (r <= 3).astype(float)
        rows.append(dict(model=rec.model, cv_f1_mean=round(folds.mean(), 4), cv_f1_sd=round(folds.std(ddof=1), 4),
                         cv_f1_folds=" ".join(f"{v:.3f}" for v in folds),
                         test_top1=round(hits1[rec.model].mean(), 4), test_top3=round(hits3[rec.model].mean(), 4)))
    out = pd.DataFrame(rows)
    best = out.iloc[0].model
    diffs = []
    for m in out.model:
        if m == best:
            diffs.append(("-", "-"))
            continue
        d3 = hits3[best] - hits3[m]
        lo, hi = boot_ci(lambda i, _: d3[i].mean(), len(y))
        diffs.append((f"{d3.mean():+.3f}", f"{lo:+.3f} to {hi:+.3f}"))
    out[f"top3_diff_{best}_minus_model"] = [d[0] for d in diffs]
    out["diff_ci95"] = [d[1] for d in diffs]
    out.to_csv(OUT / "B_model_comparison_ci.csv", index=False)
    summary["B"] = out


# ---------------------------------------------------------------- E: stability
def stability_parts(model, summary, n_draws=20):
    samples, weather = validate_real.load_inputs()
    base_rows = []
    for season, irr in validate_real.SCENARIOS:
        for s in samples.itertuples():
            wx = weather.loc[(s.zone_point, season)]
            base_rows.append(dict(N=s.N_kg_ha, P=s.P_kg_ha, K=s.K_kg_ha, pH=s.pH, temperature=wx.temperature,
                                  humidity=wx.humidity, rainfall=wx.rainfall, season=season, irrigation=irr))
    base = pd.DataFrame(base_rows)[FEATURES]
    meta = recommender.load()[1]
    P0 = model.predict_proba(base)
    top0 = np.argsort(-P0, 1)[:, :3]
    band0 = np.array([recommender.band_for(c, meta) for c in P0.max(1)])
    same1, jac, sameb = [], [], []
    for _ in range(n_draws):
        noisy = base.copy()
        for c in ("N", "P", "K"):
            noisy[c] = noisy[c] * rng.uniform(0.9, 1.1, len(noisy))
        noisy["pH"] = noisy["pH"] + rng.uniform(-0.1, 0.1, len(noisy))
        P1 = model.predict_proba(noisy)
        top1 = np.argsort(-P1, 1)[:, :3]
        same1.append(top1[:, 0] == top0[:, 0])
        jac.append([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(top0, top1)])
        sameb.append(np.array([recommender.band_for(c, meta) for c in P1.max(1)]) == band0)
    noise = dict(cases=len(base), draws=n_draws, top1_unchanged=float(np.mean(same1)),
                 top3_jaccard=float(np.mean(jac)), band_unchanged=float(np.mean(sameb)),
                 top1_unchanged_by_season={s: float(np.mean(np.array(same1)[:, base.season.values == s]))
                                           for s in base.season.unique()})

    # LIME repeat runs and SHAP-LIME agreement on 8 real inputs (one per village, Kharif rainfed)
    picks = base[(base.season == "Kharif") & (base.irrigation == "Rainfed")].drop_duplicates(subset=["N", "P", "K"]).head(8)
    lime_j, rho = [], []
    for rec in picks.to_dict("records"):
        crop = recommender.recommend_crop(rec).top[0][0]
        runs = [recommender.lime_explanation(rec, crop, num_samples=1500, seed=s) for s in range(10)]
        tops = [set(feature_of(c) for c in r.condition.head(3)) for r in runs]
        lime_j.append(np.mean([len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]))
        lime_abs = pd.concat([r.assign(feature=r.condition.map(feature_of)) for r in runs]) \
            .groupby("feature").weight.apply(lambda v: v.abs().mean()).reindex(FEATURES).fillna(0)
        sh = recommender.shap_explanation(rec, crop, nsamples=300).set_index("feature").shap.abs().reindex(FEATURES)
        rho.append(lime_abs.rank().corr(sh.rank()))
    expl = dict(inputs=len(picks), lime_runs=10, lime_top3_jaccard=float(np.mean(lime_j)),
                shap_lime_spearman_mean=float(np.mean(rho)), shap_lime_spearman_min=float(np.min(rho)))
    (OUT / "E_stability.json").write_text(json.dumps(dict(soil_noise=noise, explanations=expl), indent=2))
    summary["E"] = dict(noise=noise, expl=expl)


def feature_of(condition: str) -> str:
    for f in sorted(FEATURES, key=len, reverse=True):
        if f in condition:
            return f
    return condition


# ---------------------------------------------------------------- F: real samples, graded
def real_graded_parts(model, summary):
    samples, weather = validate_real.load_inputs()
    area = pd.read_csv(REFERENCE / "taluk_crop_area.csv").set_index("crop").drop(columns="source_table")
    dist = pd.read_csv(REFERENCE / "crop_district_area.csv").set_index("crop").area_ha
    prof = pd.read_csv(REFERENCE / "crop_profiles.csv").set_index("crop")
    classes = np.asarray(model.classes_)
    rows, cases = [], []
    for season, irr in validate_real.SCENARIOS:
        for s in samples.itertuples():
            wx = weather.loc[(s.zone_point, season)]
            rows.append(dict(N=s.N_kg_ha, P=s.P_kg_ha, K=s.K_kg_ha, pH=s.pH, temperature=wx.temperature,
                             humidity=wx.humidity, rainfall=wx.rainfall, season=season, irrigation=irr))
            cases.append((s.sample_no, s.taluk_2011, season))
    X = pd.DataFrame(rows)[FEATURES]
    raw = model.unweighted_proba(X)

    def leave_taluk_out_weights(taluk):
        a = np.array([float(dist[c] - (area.loc[c, taluk] if c in area.index else 0)) for c in classes])
        w = np.clip(a, 1, None) ** ALPHA
        return w / w.mean()

    variants = {
        "Before weighting": raw,
        "Final model (district weights)": model.predict_proba(X),
        "Leave-taluk-out weights": np.vstack([raw[i] * leave_taluk_out_weights(t) for i, (_, t, _) in enumerate(cases)]),
    }

    def rel(crop, taluk):
        return float(area.loc[crop, taluk]) if crop in area.index else 0.0

    def case_scores(top, taluk, season):
        elig = [c for c in prof.index if season in prof.loc[c, "seasons"].split(";")]
        ideal = sorted((rel(c, taluk) for c in elig), reverse=True)[:3]
        disc = 1 / np.log2(np.arange(2, 5))
        idcg = float(np.sum(np.array(ideal) / max(ideal[0], 1) * disc[:len(ideal)]))
        dcg = float(np.sum(np.array([rel(c, taluk) for c in top]) / max(ideal[0], 1) * disc))
        known = [c for c in top if c in area.index]
        hit100 = np.mean([area.loc[c, taluk] >= 100 for c in known]) if known else np.nan
        hit1000 = np.mean([area.loc[c, taluk] >= 1000 for c in known]) if known else np.nan
        return dcg / idcg if idcg > 0 else np.nan, hit100, hit1000

    clusters = np.array([c[0] for c in cases])
    out = {}
    for name, P in variants.items():
        tops = classes[np.argsort(-P, 1)[:, :3]]
        sc = np.array([case_scores(t, tal, sea) for t, (_, tal, sea) in zip(tops, cases)], float)
        out[name] = sc
    # random baseline: 3 crops sown in the season, many draws -> null distribution of the mean
    null = []
    for _ in range(300):
        sc = []
        for _, tal, sea in cases:
            elig = [c for c in prof.index if sea in prof.loc[c, "seasons"].split(";")]
            sc.append(case_scores(rng.choice(elig, 3, replace=False), tal, sea))
        null.append(np.nanmean(np.array(sc, float), axis=0))
    null = np.array(null)
    res = []
    for name, sc in out.items():
        for j, metric in enumerate(["NDCG@3 (graded by taluk area)", "Top-3 grown >=100 ha in taluk",
                                    "Top-3 grown >=1000 ha in taluk"]):
            v = float(np.nanmean(sc[:, j]))
            lo, hi = boot_ci(lambda i, _: float(np.nanmean(sc[i, j])), len(sc), clusters=clusters)
            p = float((np.sum(null[:, j] >= v) + 1) / (len(null) + 1))
            res.append(dict(variant=name, metric=metric, value=round(v, 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4),
                            random_in_season=round(float(null[:, j].mean()), 4), p_value_vs_random=round(p, 4)))
    f = pd.DataFrame(res)
    f.to_csv(OUT / "F_real_samples_graded.csv", index=False)
    summary["F"] = f


# ---------------------------------------------------------------- G: fertilizer accuracy
def fertilizer_parts(summary):
    # Biradar & Jayadeva (2021) Table 1, ragi, target 45 q/ha, Zone 7. Ranges: N kg N/ha, P kg P2O5/ha, K kg K2O/ha
    table = {
        "N": [((250, 275), 93), ((275, 300), 87), ((300, 325), 81), ((325, 350), 75), ((350, 400), 66), ((400, 500), 45)],
        "P2O5": [((5, 10), 77), ((10, 15), 73), ((15, 20), 70), ((20, 60), 55)],
        "K2O": [((100, 140), 70), ((140, 180), 58), ((180, 200), 52), ((200, 225), 45), ((225, 250), 40)],
    }
    rows = []
    for nutrient, classes_ in table.items():
        for (lo, hi), published in classes_:
            mid = (lo + hi) / 2
            soil = dict(N=300, P=15, K=150, pH=6.5)
            if nutrient == "N":
                soil["N"] = mid
            elif nutrient == "P2O5":
                soil["P"] = mid / 2.29
            else:
                soil["K"] = mid / 1.20
            req, _, _ = fertilizer.nutrient_requirement("Ragi", soil, target_yield_q_ha=45, zone="hunsur_zone7")
            rows.append(dict(check="STCR ragi, Table 1", nutrient=nutrient, soil_class=f"{lo}-{hi}",
                             published=published, app=req[nutrient], abs_error=round(abs(req[nutrient] - published), 1)))
    # RDF reproduction: soil all Medium -> rating factor 1 -> the app must return the source dose exactly
    rdf, _, _ = fertilizer.tables()
    soil_med = dict(N=300, P=20, K=200, pH=7.0)
    for crop, row in rdf.iterrows():
        age = None
        if isinstance(row.age_rule, str):
            age = 20
        req, _, _ = fertilizer.nutrient_requirement(crop, soil_med, age_years=age)
        for n in ("N", "P2O5", "K2O"):
            rows.append(dict(check="RDF reproduction (Medium soil)", nutrient=n, soil_class=crop,
                             published=float(row[n]), app=req[n], abs_error=round(abs(req[n] - float(row[n])), 1)))
    # Product arithmetic: cotton worked example in the testing report (hand calculation)
    plan = fertilizer.recommend("Cotton", dict(N=188, P=41, K=143, pH=7.5))
    hand = {"DAP": 30 / 0.46, "Urea": (100 - 30 / 0.46 * 0.18) / 0.46, "MOP": 40 / 0.60}
    for k, v in hand.items():
        rows.append(dict(check="Product arithmetic (cotton example)", nutrient=k, soil_class="N188 P41 K143",
                         published=round(v, 1), app=plan.products[k], abs_error=round(abs(plan.products[k] - v), 1)))
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "G_fertilizer_accuracy.csv", index=False)
    summary["G"] = g.groupby(["check", "nutrient"]).abs_error.agg(["count", "mean", "max"]).round(2)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    model, meta, _ = recommender.load()
    df = pd.read_csv(PROCESSED / "mysuru_crop_dataset.csv")
    _, (X_fit, y_fit), _, _, (X_test, y_test) = make_splits(df[FEATURES], df[TARGET])
    summary = {}
    print("A, C, D: test set ..."); test_set_parts(model, meta, X_test, y_test, summary)
    print("B: model comparison ..."); model_comparison_parts(X_fit, y_fit, X_test, y_test, summary)
    print("E: stability ..."); stability_parts(model, summary)
    print("F: real samples ..."); real_graded_parts(model, summary)
    print("G: fertilizer ..."); fertilizer_parts(summary)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    for k in "ABCDEFG":
        print(f"\n===== {k} =====")
        v = summary[k]
        if isinstance(v, dict):
            print(json.dumps({kk: (vv if not isinstance(vv, pd.DataFrame) else vv.to_dict("records")) for kk, vv in v.items()},
                             indent=1, default=str)[:4000])
        else:
            print(v.to_string())
    print(f"\nDone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
