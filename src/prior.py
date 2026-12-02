"""Area weighting (prior adjustment) for the crop model.

The training data give every crop the same number of records, so the classifier alone treats a 17 ha crop
like a 124,000 ha crop. The final model multiplies each crop's probability by (district area) ** ALPHA and
renormalises. This is the standard Bayes prior correction for a classifier trained on balanced classes.
ALPHA = 0.5 (square root) keeps soil and season in control while damping crops that are rare in Mysuru.
Areas: data/reference/crop_district_area.csv (PMKSY District Irrigation Plan Mysuru; ICAR-CRIDA plan).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

ALPHA = 0.5


def area_weights(classes, reference_dir, alpha=ALPHA) -> np.ndarray:
    area = pd.read_csv(reference_dir / "crop_district_area.csv").set_index("crop").area_ha
    w = np.array([float(area[c]) for c in classes]) ** alpha
    return w / w.mean()


class AreaWeightedClassifier(ClassifierMixin, BaseEstimator):
    """Wraps a fitted classifier; probabilities are re-weighted by crop area and renormalised."""

    def __init__(self, base, weights, alpha=ALPHA):
        self.base = base
        self.weights = np.asarray(weights, float)
        self.alpha = alpha
        self.classes_ = base.classes_

    def fit(self, X, y=None):
        return self                     # base model is already fitted

    def unweighted_proba(self, X):
        return self.base.predict_proba(X)

    def predict_proba(self, X):
        p = self.base.predict_proba(X) * self.weights
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
