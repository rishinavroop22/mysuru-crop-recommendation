"""Module 2 and 5: train and compare 5 models, calibrate the best, set confidence thresholds.

No data leakage:
  * one stratified 80/20 train/test split first; the test set is used only at the end
  * scaling and one-hot encoding live inside the pipeline, fitted on training folds only
  * the training part is split again: fit (70 %), calibration (15 %), threshold validation (15 %)
Run once:  python -m src.train      (the app only loads the saved model)
"""
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, top_k_accuracy_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import CATEGORICAL_FEATURES, FEATURES, MODELS, NUMERIC_FEATURES, PROCESSED, REFERENCE, REPORTS, SEED, TARGET
from .generate_dataset import fits_profile
from .prior import ALPHA, AreaWeightedClassifier, area_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CANDIDATES = {
    "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                      {"clf__max_depth": [None, 12], "clf__min_samples_leaf": [1, 5]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 5, 10]}),
    "SVM": (SVC(probability=True, random_state=SEED),
            {"clf__C": [1, 10], "clf__gamma": ["scale", 0.1]}),
    "KNN": (KNeighborsClassifier(),
            {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["uniform", "distance"]}),
    "Logistic Regression": (LogisticRegression(max_iter=3000),
                            {"clf__C": [0.1, 1, 10]}),
}


def make_splits(X, y):
    """Stratified 80/20 train/test, then train -> fit 70 % / calibration 15 % / threshold-validation 15 %.
    Returns (train, fit, cal, thr, test), each as (X, y). Used by train.py and evaluate.py."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_fit, X_hold, y_fit, y_hold = train_test_split(X_train, y_train, test_size=0.30, stratify=y_train, random_state=SEED)
    X_cal, X_thr, y_cal, y_thr = train_test_split(X_hold, y_hold, test_size=0.50, stratify=y_hold, random_state=SEED)
    return (X_train, y_train), (X_fit, y_fit), (X_cal, y_cal), (X_thr, y_thr), (X_test, y_test)


def make_pipeline(clf) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def expected_calibration_error(conf, correct, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier_multiclass(proba, y_true, classes) -> float:
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def suitability_rate(X: pd.DataFrame, pred, profiles: pd.DataFrame) -> float:
    """Share of predictions whose crop profile the input record actually satisfies."""
    prof = profiles.set_index("crop")
    ok = [fits_profile(rec, prof.loc[c].rename(None).to_frame().T.assign(crop=c).itertuples().__next__())
          for rec, c in zip(X.to_dict("records"), pred)]
    return float(np.mean(ok))


def pick_thresholds(conf, correct, targets=(("High", 0.80), ("Moderate", 0.70)), min_n=30, weights=None):
    """Bands from the top down. Each band starts at the lowest confidence where the records INSIDE that band
    (below the band above it) still reach the band's target accuracy, with at least min_n records.
    Record weights = the model's area weights, when given."""
    order = np.argsort(-conf)
    w = np.ones_like(conf) if weights is None else np.asarray(weights, float)
    c, k, w = conf[order], correct[order], w[order]
    out, start = {}, 0
    for name, target in targets:
        kk, ww = k[start:], w[start:]
        cum_acc = np.cumsum(kk * ww) / np.cumsum(ww)
        idx = [i for i in range(min_n - 1, len(kk)) if cum_acc[i] >= target]
        if idx:
            end = max(idx)
            out[name] = float(c[start + end])
            start = start + end + 1
        else:
            out[name] = None
    return out


def band(conf: float, thr: dict) -> str:
    if thr.get("High") is not None and conf >= thr["High"]:
        return "High"
    if thr.get("Moderate") is not None and conf >= thr["Moderate"]:
        return "Moderate"
    return "Uncertain"


def main():
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(PROCESSED / "mysuru_crop_dataset.csv")
    profiles = pd.read_csv(REFERENCE / "crop_profiles.csv")
    X, y = df[FEATURES], df[TARGET]

    (X_train, y_train), (X_fit, y_fit), (X_cal, y_cal), (X_thr, y_thr), (X_test, y_test) = make_splits(X, y)
    print(f"train-fit {len(X_fit)}  calibration {len(X_cal)}  threshold-val {len(X_thr)}  test {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = [], {}
    for name, (clf, grid) in CANDIDATES.items():
        gs = GridSearchCV(make_pipeline(clf), grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(X_fit, y_fit)
        model = gs.best_estimator_
        fitted[name] = model
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        results.append({
            "model": name, "best_params": json.dumps(gs.best_params_),
            "cv_f1_macro": round(gs.best_score_, 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_precision_macro": round(precision_score(y_test, pred, average="macro", zero_division=0), 4),
            "test_recall_macro": round(recall_score(y_test, pred, average="macro", zero_division=0), 4),
            "test_f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
            "test_top3_accuracy": round(top_k_accuracy_score(y_test, proba, k=3, labels=model.classes_), 4),
            "test_suitability_rate": round(suitability_rate(X_test, pred, profiles), 4),
        })
        fig, ax = plt.subplots(figsize=(13, 11))
        ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=90, colorbar=False)
        ax.set_title(f"Confusion matrix - {name} (test set)")
        fig.tight_layout()
        fig.savefig(REPORTS / f"confusion_{name.lower().replace(' ', '_')}.png", dpi=110)
        plt.close(fig)
        print(f"  {name:20s} CV F1 {gs.best_score_:.3f}  test acc {results[-1]['test_accuracy']:.3f}  "
              f"top3 {results[-1]['test_top3_accuracy']:.3f}  suitable {results[-1]['test_suitability_rate']:.3f}")

    res = pd.DataFrame(results).sort_values("cv_f1_macro", ascending=False)
    res.to_csv(REPORTS / "model_comparison.csv", index=False)
    best_name = res.iloc[0]["model"]
    best = fitted[best_name]

    ax = res.set_index("model")[["test_accuracy", "test_f1_macro", "test_top3_accuracy", "test_suitability_rate"]].plot.bar(figsize=(10, 5))
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison (test set)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(REPORTS / "model_comparison.png", dpi=110)
    plt.close()

    # ---- Calibration (fitted on the calibration split only) ----
    calibrated = CalibratedClassifierCV(FrozenEstimator(best), method="sigmoid")
    calibrated.fit(X_cal, y_cal)

    calib_report = {}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label, mdl in (("Before calibration", best), ("After calibration", calibrated)):
        for split, Xs, ys in (("threshold_val", X_thr, y_thr), ("test", X_test, y_test)):
            p = mdl.predict_proba(Xs)
            conf = p.max(axis=1)
            correct = (mdl.classes_[p.argmax(axis=1)] == ys.values).astype(float)
            calib_report[f"{label} | {split}"] = {
                "ECE": round(expected_calibration_error(conf, correct), 4),
                "Brier": round(brier_multiclass(p, ys.values, mdl.classes_), 4),
                "accuracy": round(correct.mean(), 4),
                "mean_confidence": round(conf.mean(), 4),
            }
            if split == "test":
                frac, mean_pred = calibration_curve(correct, conf, n_bins=10, strategy="quantile")
                ax.plot(mean_pred, frac, marker="o", label=label)
    ax.set_xlabel("Predicted confidence (top crop)")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"Reliability diagram - {best_name} (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "reliability_diagram.png", dpi=110)
    plt.close(fig)

    # Keep sigmoid calibration only if it lowers ECE on the threshold-validation split
    ece_before = calib_report["Before calibration | threshold_val"]["ECE"]
    ece_after = calib_report["After calibration | threshold_val"]["ECE"]
    use_calibrated = ece_after < ece_before
    calibration_decision = (f"sigmoid calibration {'kept' if use_calibrated else 'not kept'}: validation ECE "
                            f"{ece_before:.4f} before vs {ece_after:.4f} after")
    if not use_calibrated:
        calibrated = best
    print(calibration_decision)

    # ---- Area weighting: final model = classifier x (Mysuru crop area) ** ALPHA ----
    weights = area_weights(calibrated.classes_, REFERENCE)
    final = AreaWeightedClassifier(calibrated, weights)
    w_of = dict(zip(final.classes_, weights))
    rec_w_thr = np.array([w_of[c] for c in y_thr.values])     # records weighted like Mysuru's crop areas
    rec_w_test = np.array([w_of[c] for c in y_test.values])

    def scores(mdl, Xs, ys, w):
        p = mdl.predict_proba(Xs)
        pred = mdl.classes_[p.argmax(axis=1)]
        top3 = np.array([t in mdl.classes_[np.argsort(-row)[:3]] for row, t in zip(p, ys.values)])
        return {"top1_accuracy": round(float(np.average(pred == ys.values, weights=w)), 4),
                "top3_accuracy": round(float(np.average(top3, weights=w)), 4),
                "suitability_rate": round(suitability_rate(Xs, pred, profiles), 4)}
    weighting_report = {
        "alpha": ALPHA,
        "source": "data/reference/crop_district_area.csv (PMKSY DIP Mysuru; ICAR-CRIDA plan)",
        "test, equal crop shares | before weighting": scores(calibrated, X_test, y_test, None),
        "test, equal crop shares | after weighting": scores(final, X_test, y_test, None),
        "test, crop shares weighted by sqrt(area) | before weighting": scores(calibrated, X_test, y_test, rec_w_test),
        "test, crop shares weighted by sqrt(area) | after weighting": scores(final, X_test, y_test, rec_w_test),
    }
    print("Area weighting:", json.dumps(weighting_report, indent=1))
    calibrated = final

    # ---- Confidence thresholds chosen on threshold-validation data ----
    p_thr = calibrated.predict_proba(X_thr)
    conf_thr = p_thr.max(axis=1)
    correct_thr = (calibrated.classes_[p_thr.argmax(axis=1)] == y_thr.values).astype(float)
    top3_thr = np.array([t in calibrated.classes_[np.argsort(-row)[:3]] for row, t in zip(p_thr, y_thr.values)], float)
    thresholds = pick_thresholds(conf_thr, correct_thr, weights=rec_w_thr)
    thresholds_top3 = pick_thresholds(conf_thr, top3_thr, weights=rec_w_thr)

    # Accuracy-vs-confidence curve plot
    order = np.argsort(-conf_thr)
    cum = np.cumsum(correct_thr[order]) / np.arange(1, len(order) + 1)
    cum3 = np.cumsum(top3_thr[order]) / np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(conf_thr[order], cum, label="Top-1 accuracy of predictions at or above confidence")
    ax.plot(conf_thr[order], cum3, label="Top-3 accuracy at or above confidence")
    ax.invert_xaxis()
    ax.set_xlabel("Confidence cut-off")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs confidence (threshold-validation set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "accuracy_vs_confidence.png", dpi=110)
    plt.close(fig)

    # ---- Check thresholds once on the untouched test set ----
    p_test = calibrated.predict_proba(X_test)
    conf_test = p_test.max(axis=1)
    pred_test = calibrated.classes_[p_test.argmax(axis=1)]
    top3_test = np.array([t in calibrated.classes_[np.argsort(-row)[:3]] for row, t in zip(p_test, y_test.values)])
    bands = np.array([band(c, thresholds_top3) for c in conf_test])
    band_check = {}
    for b in ("High", "Moderate", "Uncertain"):
        m = bands == b
        band_check[b] = {"n": int(m.sum()),
                         "top1_accuracy": round(float(np.average(pred_test[m] == y_test.values[m], weights=rec_w_test[m])), 4) if m.any() else None,
                         "top3_accuracy": round(float(np.average(top3_test[m], weights=rec_w_test[m])), 4) if m.any() else None}

    joblib.dump(calibrated, MODELS / "final_model.joblib", compress=3)
    meta = {
        "best_model": best_name,
        "selection": "highest 5-fold cross-validated macro F1 on the training-fit split",
        "classes": list(calibrated.classes_),
        "features": FEATURES,
        "thresholds_top1": thresholds,
        "thresholds_used": thresholds_top3,
        "threshold_rule": "from the top down, the lowest confidence of the final (area-weighted) model at which the predictions inside each band reach "
                          "80 % (High) / 70 % (Moderate) top-3 accuracy on the threshold-validation split, with records "
                          "weighted by the square root of their crop's Mysuru area (same weights as the model)",
        "area_weighting": weighting_report,
        "band_check_test": band_check,
        "calibration": calib_report,
        "calibration_decision": calibration_decision,
        "baseline_random_accuracy": round(1 / y.nunique(), 4),
        "feature_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in NUMERIC_FEATURES},
        "categories": {c: sorted(X_train[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
        "seed": SEED,
        "train_seconds": round(time.time() - t0, 1),
    }
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    X_fit.sample(100, random_state=SEED).to_csv(MODELS / "background_sample.csv", index=False)
    print(res[["model", "cv_f1_macro", "test_accuracy", "test_f1_macro", "test_top3_accuracy", "test_suitability_rate"]].to_string(index=False))
    print("Best:", best_name)
    print("Calibration:", json.dumps(calib_report, indent=1))
    print("Thresholds (top-1 target):", thresholds, " used (top-3 target):", thresholds_top3)
    print("Test check by band:", band_check)
    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
