# Testing and verification report

Run: `python -m pytest -q`. Result: **50 passed** (Python 3.14.2, Windows 11).

## Automated tests (`tests/test_system.py`)

| Area | What is checked | Tests |
|---|---|---|
| Soil thresholds | N, P, K classes at and either side of every threshold (279.9 / 280 / 560 / 560.1 ...) | 12 |
| pH classes | 6.49 / 6.5 / 7.5 / 7.51 | 4 |
| Unit conversion | P x 2.29 = P2O5, K x 1.20 = K2O | 1 |
| Invalid input | Negative, pH 12, text, missing key, None, NaN are all rejected | 6 |
| Minimum and maximum values | The lowest and highest accepted values work; just above the maximum is rejected | 1 |
| Overall soil condition | Good / Fair / Needs attention from the number of Low nutrients and non-neutral pH (project rule) | 1 |
| Real samples | The 86 Mysuru samples classify as expected (82 N Low) | 1 |
| Urea after DAP | Urea = (N - DAP x 0.18) / 0.46; no urea when DAP covers N; SSP route | 3 |
| Rating chart | Cotton: N Low x1.25, P High x0.75, K Medium x1 gives 100:30:40 | 1 |
| Soil response | Paddy dose is higher on Low soil than on High soil for N, P and K | 1 |
| Perennials | Coconut 177 palms/ha at 7.5 m; year-1 dose = 1/3 of the adult dose; field totals | 1 |
| Missing data | Mango without plant age is refused | 1 |
| Explanation and method | Every product has a reason tied to the soil status; field and tree crops get their application method | 1 |
| STCR (ragi, Zone 7) | Equations reproduce the published table (soil N 210 -> 110 kg N, 525 -> 22 kg N; P class >60 -> 25 kg P2O5); not used in Zone 6 | 2 |
| Sapota age bands | 2-year-old 250:125:125, 12-year-old 1000:500:750 | 1 |
| Stage splits | Stage amounts add up to the total (DAP, MOP, and N from urea + DAP) | 1 |
| Reference data | Every crop has fertilizer and stage data; splits sum to 100 % | 1 |
| Dataset | Generator is reproducible with seed 42; every record meets its crop's profile | 1 |
| Saved model | Loads without training; 24 classes; same feature list | 1 |
| Prediction | Top 3 sorted; band is valid; no warning for a normal input | 1 |
| Reliability | Rainfall 4,000 mm is flagged out of range, band forced to Uncertain | 1 |
| Leakage guard | Model selected on cross-validation, not on the test set | 1 |
| SHAP and LIME | Both run on the saved model and return finite values for every feature | 1 |
| Area weighting | Final probabilities sum to 1; a 17 ha crop (onion) is damped, never boosted | 1 |
| Real-sample validation inputs | All 86 samples have a taluk; every taluk is in the PMKSY table | 1 |
| Evaluation helpers | Rank / MRR, weighted ECE and LIME feature parsing give known answers | 1 |
| Fertilizer vs published STCR table | All 15 closed soil classes within 3 kg/ha; RDF reproduced exactly for all 24 crops | 1 |
| Integration | Full workflow: soil, crop, fertilizer; field totals scale with area | 1 |

## Manual app check

All 8 sections were opened in the running app with a real Mysuru sample (N 188, P 41, K 143, pH 7.0, Kharif, rainfed):
Home, Soil assessment, Crop recommendation, Fertilizer recommendation, Confidence and reliability, SHAP, LIME and Final summary. All rendered without errors. The Final summary uses the same fertilizer settings as the Fertilizer page (P source, spacing, age, STCR target), so the two pages show the same quantities.

## Worked fertilizer example (checked by hand)

Cotton, soil N 188 (Low), P 41 (High), K 143 (Medium), 1 ha.
RDF 80:40:40. Requirement: N 80 x 1.25 = 100, P2O5 40 x 0.75 = 30, K2O 40 x 1.00 = 40 kg/ha.
DAP = 30 / 0.46 = 65.2 kg (supplies 65.2 x 0.18 = 11.7 kg N).
Urea = (100 - 11.7) / 0.46 = 191.9 kg. MOP = 40 / 0.60 = 66.7 kg. The app shows the same values.

## Model results (test set, 2,400 records never used in training)

Dataset: 12,000 records (500 per crop). It was enlarged from 4,800 so that the confidence cut-offs are chosen from about 900 validation records instead of 360. Seasons and Zone 7 shares come from the PMKSY Mysuru crop-area tables.

| Model | CV macro F1 | Accuracy | Precision | Recall | Macro F1 | Top-3 accuracy | Agronomically suitable |
|---|---|---|---|---|---|---|---|
| **Random Forest (selected)** | 0.279 | 0.299 | 0.284 | 0.299 | 0.268 | 0.660 | 0.995 |
| SVM | 0.268 | 0.289 | 0.269 | 0.289 | 0.253 | 0.637 | 0.988 |
| Decision Tree | 0.267 | 0.283 | 0.273 | 0.283 | 0.257 | 0.604 | 0.994 |
| Logistic Regression | 0.256 | 0.274 | 0.259 | 0.274 | 0.233 | 0.619 | 0.960 |
| KNN | 0.245 | 0.266 | 0.245 | 0.266 | 0.237 | 0.606 | 0.967 |

Random guessing gives 4.2 %. "Agronomically suitable" means the input actually meets the predicted crop's cited requirements. Exact-match accuracy is limited because the median record fits 8 crops and fewer than 1 % of records fit their own crop alone (see the dataset datasheet). These scores measure agreement with the knowledge base, not field accuracy. The saved model is compressed (16.5 MB) and loads in under a second.

## Area weighting (final model)

The five classifiers above are trained on equal numbers of records per crop. The final model multiplies each crop's Random Forest probability by the square root of its Mysuru district area (`data/reference/crop_district_area.csv`, from the PMKSY District Irrigation Plan and the ICAR-CRIDA plan) and renormalises (`src/prior.py`). This is the standard prior correction for a classifier trained on balanced classes; the square root keeps soil and season in control.

| Test set (2,400 records) | Top-1 | Top-3 | Agronomically suitable |
|---|---|---|---|
| Equal crop shares, before weighting | 29.9 % | 66.0 % | 99.5 % |
| Equal crop shares, after weighting | 24.5 % | 57.0 % | 99.1 % |
| Records weighted by sqrt(area), before weighting | 30.0 % | 62.9 % | 99.5 % |
| Records weighted by sqrt(area), after weighting | **41.0 %** | **72.2 %** | 99.1 % |

On a test set where every crop is equally common, the weighting lowers accuracy, as expected. When test records count in proportion to the same area weights, it raises accuracy. Its real purpose is shown on the real samples below.

## Confidence calibration and thresholds

* Sigmoid calibration was fitted on a separate calibration split. It did **not** improve validation ECE (0.043 before, 0.086 after), so the uncalibrated Random Forest is used before area weighting.
* Thresholds are set on the threshold-validation split (900 records, each weighted like the model's area weights), from the top down: **High** starts at the lowest confidence where the records in the High band reach 80 % top-3 accuracy; **Moderate** starts where the records between the two cut-offs reach 70 %. Each band must meet its target with its own records (at least 30).
* **Why 80 % and not 90 %.** A typical Mysuru record suits about 8 crops; no confidence level reached 90 % top-3 accuracy, so a 90 % High band would never be shown.
* Cut-offs: High from 0.34, Moderate from 0.28, otherwise Uncertain.
* Check on the untouched test set (records weighted the same way):

| Band | Records | Top-1 accuracy | Top-3 accuracy |
|---|---|---|---|
| High | 1,549 | 51 % | **81 %** (target 80 %, met) |
| Moderate | 312 | 28 % | 64 % (target 70 %, **not met**) |
| Uncertain | 539 | 19 % | 50 % |

* The bands rank reliability correctly (High > Moderate > Uncertain). The Moderate band is narrow and missed its target on the test set; it should be read as "less reliable than High", not as a 70 % guarantee.
* The reliability diagram is `reliability_diagram.png` and the accuracy-versus-confidence curve is `accuracy_vs_confidence.png` (both for the classifier before area weighting).

## Independent check on real Mysuru soil samples

Script: `python -m src.validate_real`. Outputs: `reports/real_sample_validation_*.csv`.

**Method.** The 86 real Soil Health Card samples (2024-25) were never used as training labels. Each sample's village was placed in its taluk (OpenStreetMap boundaries; Saligrama counted as KR Nagara and Saraguru as H D Kote, their taluks in 2011). Each sample was run through the saved model in 5 scenarios (Kharif rainfed, Kharif irrigated, Rabi, Summer, Whole year), using the NASA median weather for its zone: 430 cases. A recommended crop counts as **locally realistic** if the PMKSY District Irrigation Plan shows it grown on at least 100 ha in that taluk (taluk tables 38, 44, 53, 56, 59; 19 crops). Coconut, arecanut, papaya, guava and onion have only district totals, so they are left out of the score. The baseline picks 3 random crops that are sown in the same season.

**Result** (430 cases; the final model includes area weighting; the earlier unweighted model is shown for comparison).

| Measure | Final model | Before weighting | Random crops in season |
|---|---|---|---|
| Recommended crops grown on 100 ha or more in the taluk | **82.6 %** | 75.7 % | 75.6 % |
| Recommended crops grown on 1,000 ha or more in the taluk | **52.2 %** | 37.6 % | 36 % |
| Top crop grown on 100 ha or more in the taluk | **87.9 %** | 67.7 % | - |
| At least one of the top 3 grown in the taluk | 99.3 % | 92.8 % | 94 % |
| Top-3 slots given to crops under 100 ha in the whole district (papaya, onion, guava) | **1.9 %** | 11.2 % | - |

**What this shows.** Before weighting, the model did no better than a random choice among crops of the same season at matching what farmers in the taluk grow, because every crop had the same number of training records (onion, 17 ha, was the top Kharif-irrigated pick for 41 of 86 samples). With area weighting, the recommendations match local cropping clearly better than chance, and rare crops are no longer pushed.

**Caution.** The area weights (district totals) and the check (taluk figures) come from the same PMKSY document, so this check is not fully independent. It shows that the weighting does what it is meant to do; it is not proof of field performance. Field outcome data (which crop did well on which soil) are not available.

## Extended evaluation (`python -m src.evaluate`, outputs in `reports/evaluation/`)

All figures are for the saved final model (Random Forest + area weighting) unless stated. Intervals are 95 % bootstrap intervals (1,000 resamples; real samples resampled by sample, not by case).

### A. Ranking and suitability (test set, 2,400 records)

Exact-match accuracy is a poor target here because a typical record suits about 8 crops, so ranking and suitability measures are added.

| Metric | Equal crop shares | Records weighted by sqrt(area) |
|---|---|---|
| Top-1 accuracy | 24.5 % (22.8-26.3) | 41.0 % (38.2-43.7) |
| Top-3 accuracy | 57.0 % (55.2-59.1) | 72.2 % (70.2-74.3) |
| Mean reciprocal rank | 0.460 (0.448-0.473) | 0.595 (0.576-0.612) |
| **Suitable@1**: top crop fits the soil and season | 99.1 % (98.7-99.4) | 99.8 % |
| **Suitable@3**: share of the top 3 that fit | 97.1 % (96.6-97.5) | 97.6 % |
| Macro F1 | 0.184 (0.169-0.195) | - |

Random guessing: top-1 4.2 %, top-3 12.5 %. Top-k curve: `A_topk_curve.png`. Read together: the model almost never recommends an unsuitable crop (97-99 %), but which of the several suitable crops it ranks first often differs from the label.

### B. Error bars on the model comparison

| Model | CV macro F1, mean ± sd (5 folds) | Test top-3 | Random Forest top-3 minus this model (95 % CI) |
|---|---|---|---|
| **Random Forest** (selected) | 0.279 ± 0.003 | 66.0 % | - |
| SVM | 0.268 ± 0.008 | 63.7 % | +2.3 points (+0.7 to +3.7) |
| Decision Tree | 0.267 ± 0.005 | **69.1 %** | **-3.1 points (-4.9 to -1.4)** |
| Logistic Regression | 0.256 ± 0.007 | 61.9 % | +4.0 points (+2.3 to +5.8) |
| KNN | 0.245 ± 0.012 | 60.6 % | +5.4 points (+3.5 to +7.2) |

(These are the five classifiers before area weighting.) Random Forest has the best cross-validated macro F1 by a margin larger than the fold spread, so the selection rule (fixed before testing) is robust. **However, the Decision Tree has a significantly higher top-3 accuracy on the test set.** The model was chosen on top-1 macro F1, as planned; if top-3 were the selection criterion, the Decision Tree would be chosen. This is reported rather than changed after seeing the test set.

### C. Calibration of the final model (the confidence shown in the app)

| Test records | ECE | Brier | Log loss | Mean confidence | Top-1 accuracy |
|---|---|---|---|---|---|
| Weighted by sqrt(area) (the population the weighting assumes) | **0.035** | 0.723 | 1.655 | 44.3 % | 41.0 % |
| Equal crop shares | 0.188 | 0.902 | 2.188 | 43.3 % | 24.5 % |

The app's confidence is well calibrated for the crop mix it is designed for (ECE 0.035), and over-confident if all 24 crops were equally common (which they are not in Mysuru). Reliability diagram: `C_reliability_final_model.png`. Risk-coverage curve (`C_risk_coverage.png`, AURC 0.430): keeping only the most confident 20 % of predictions raises top-3 accuracy to about 90 % and top-1 to about 68 %; at the High cut-off (65 % of predictions kept) top-3 is about 81 %. The app now shows these final-model charts; the earlier ones (before weighting) are kept in an expander.

### D. Per crop and by crop type (`D_per_crop_metrics.csv`, `D_confusion_by_crop_type.png`)

* Best recognised (F1): tobacco 0.53, mango 0.41, sugarcane 0.41, arecanut 0.36, paddy 0.32 (paddy is predicted most often: 515 times for 100 true records).
* Rarely or never ranked first: onion, papaya, beans, red gram and guava (top-3 recall 0-20 %). Onion, papaya and guava are tiny crops in Mysuru, which the area weighting deliberately damps. **Red gram (4,400 ha) and black gram (8,100 ha) are under-recommended (top-3 recall 8 % and 19 %)**: they share soil and season with more widespread crops (horse gram, cowpea, ragi) and lose to them after weighting. This is a known limitation.
* Crop type predicted correctly in 39 % of records: commercial crops 75 %, cereals 58 %, plantation 41 %, fruits 37 %, pulses 31 %, vegetables 10 %. Only 19 % of wrong predictions stay within the same crop type; the rest go to a different type (mostly towards paddy or sugarcane when irrigated).

### E. Stability

* **Soil-test noise** (86 real samples × 5 seasons, 20 draws of N, P, K ±10 % and pH ±0.1): the top crop stays the same in **88 %** of cases (Summer 99 %, Kharif 88 %, Whole year 90 %, Rabi 76 %); the top-3 lists overlap 86 % (Jaccard); the reliability band stays the same in 89 %.
* **LIME repeatability** (8 real inputs × 10 runs): the top-3 features agree 79 % (Jaccard) between runs.
* **SHAP vs LIME** (same 8 inputs): feature-importance ranks agree with mean Spearman correlation 0.76 (lowest 0.43).

### F. Real samples, graded by taluk crop area (`F_real_samples_graded.csv`)

NDCG@3 scores the top 3 by how much of each crop is grown in the sample's taluk (1 = the three largest crops of that season, in order). p-values compare with 300 random draws of 3 in-season crops (smallest possible p = 0.003).

| Model | NDCG@3 | Top-3 grown >= 100 ha | Top-3 grown >= 1,000 ha | p vs random |
|---|---|---|---|---|
| Before weighting | 0.41 (0.38-0.44) | 78.0 % | 37.8 % | 0.003-0.01 |
| **Final model (district weights)** | **0.61 (0.59-0.64)** | **83.5 %** | **50.7 %** | 0.003 |
| **Leave-taluk-out weights** | **0.60 (0.58-0.63)** | **82.6 %** | **49.2 %** | 0.003 |
| Random crops in season | 0.31 | 73.8 % | 35.2 % | - |

**Leave-taluk-out** recomputes the area weights for each sample without its own taluk's figures, which removes the circularity noted earlier. The results barely change (0.61 → 0.60), so the improvement is not an artefact of using the same taluk data for weighting and checking. (These figures use in-season random crops and per-case averaging, so they differ slightly from the earlier simple check.)

### G. Fertilizer module accuracy (`G_fertilizer_accuracy.csv`)

| Check | Cases | Mean absolute error | Largest error |
|---|---|---|---|
| STCR ragi vs published Table 1 (Biradar & Jayadeva 2021), class mid-points: N | 6 classes | 1.5 kg N/ha | 2.7 |
| Same: P₂O₅ | 4 classes | 0.4 kg/ha | 0.8 |
| Same: K₂O | 5 classes | 0.9 kg/ha | 1.6 |
| Recommended dose reproduced on Medium soil (24 crops × N, P₂O₅, K₂O) | 72 | 0 | 0 |
| Product arithmetic (DAP, urea, MOP; cotton worked example) | 3 | 0 | 0 |

The small STCR differences come from using class mid-points; the paper does not state the exact soil value used for each class. Open-ended classes (e.g. "<250") are excluded because they have no mid-point.

## Fresh install check

The project folder was copied to a new location and installed into a new, empty virtual environment from `requirements.txt` (no package cache), following the README.
* Install: all pinned packages installed from PyPI without errors (Python 3.14.2, Windows 11).
* `pytest`: 48 passed.
* App: started from the copy; all 8 sections opened without errors.
* Full rebuild (`src.weather`, `src.generate_dataset`, `src.train`) in the copy: the dataset is byte-identical, and the model comparison and confidence cut-offs are the same as the delivered model.
* `src.validate_real`: same results as reported above.
* Python version: the pinned numpy 2.5.5 and shap 0.54.1 require Python 3.12 or newer (checked on PyPI); the README states this. Python 3.12 and 3.13 were not tested on a machine, only 3.14.

## Still to do (independent validation, plan Section 7)

* Independent real-sample check: done (430 cases from 86 real samples, see above). It shares its source with the area weights, and field outcome data (which crop did well) are not available.
* Reference values: 11 of 24 fertilizer doses verified, 12 partial, 1 pending (brinjal); all 24 crops have a Mysuru source (see `crop_evidence_matrix.md`).
* STCR: ragi (Zone 7) uses the AICRP-STCR equations. Other crops use the rating-chart method, and the app shows which method was used for each nutrient.
