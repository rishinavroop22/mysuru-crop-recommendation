# Soil Nutrition-Based Crop and Fertilizer Recommendation System (Mysuru District)

A Streamlit application for Mysuru district, Karnataka that:

1. assesses soil N, P, K and pH against Soil Health Card ratings,
2. recommends crops (24 Mysuru crops) with machine learning, comparing Random Forest, Decision Tree, SVM, KNN and Logistic Regression,
3. calculates soil-test-based fertilizer type, quantity and stage-wise timing (nitrogen supplied by DAP is counted before urea; perennials per plant by age and spacing),
4. explains each recommendation with SHAP and LIME,
5. reports prediction confidence with validated reliability bands.

**Online version:** https://mysuru-crop-recommendation.streamlit.app (it may take about a minute to wake up if nobody has used it recently).

A `Dockerfile` is included for hosting the app in a container (port 8501).

## Install (Windows)

**1. Install Python 3.12 or newer** from https://www.python.org/downloads/ (numpy and shap need 3.12+; developed and tested on Python 3.14.2, Windows 11). In the installer, tick **"Add python.exe to PATH"**. Check in a new PowerShell window:

```powershell
python --version
```

**2. Unzip the project** to a short path, for example `C:\mysuru_crop_system`, and open PowerShell in that folder:

```powershell
cd C:\mysuru_crop_system
```

**3. Create a virtual environment and install the packages** (needs internet, about 400 MB, 5-10 minutes):

```powershell
python -m venv C:\venvs\mysuru-crop
C:\venvs\mysuru-crop\Scripts\python.exe -m pip install -r requirements.txt
```

Keep the project and the virtual environment in short paths (as above). Very long folder paths make some Windows DLLs fail to load.

## Run the app

From the project folder:

```powershell
C:\venvs\mysuru-crop\Scripts\python.exe -m streamlit run app.py
```

The browser opens at http://localhost:8501. The trained model in `models/` is loaded at start-up; the app never retrains. Stop it with Ctrl+C.

These commands call the environment's `python.exe` directly, so there is no need to run `activate`. (If you prefer to activate and PowerShell says "running scripts is disabled", run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use the commands above.)

## Test

```powershell
C:\venvs\mysuru-crop\Scripts\python.exe -m pytest -q
```

## Rebuild everything from the sources (optional)

Run from the project folder with the environment's Python (`C:\venvs\mysuru-crop\Scripts\python.exe` in place of `python`, or after activating). The rebuild is reproducible (seed 42): it gives the same dataset, model comparison and thresholds.

```powershell
python -m src.weather            # NASA POWER monthly CSVs -> seasonal weather table
python -m src.generate_dataset   # -> data/processed/mysuru_crop_dataset.csv (seed 42)
python -m src.train              # 5 models, calibration, thresholds -> models/, reports/
python -m src.validate_real      # check on the 86 real Mysuru samples -> reports/
python -m src.evaluate           # extended evaluation (~5 min) -> reports/evaluation/
python -m pytest -q              # 50 tests
```

## Folder layout

| Path | Contents |
|---|---|
| `app.py` | Streamlit app (8 sections) |
| `src/soil.py` | Module 1: soil classification, unit conversion, input validation |
| `src/generate_dataset.py` | Dataset generator with overlap check |
| `src/train.py` | Modules 2 and 5: training, comparison, calibration, area weighting, thresholds |
| `src/prior.py` | Area weighting: crop probability x (Mysuru district area) ^ 0.5 |
| `src/evaluate.py` | Extended evaluation: ranking, error bars, final-model calibration, per crop, stability, graded real-sample check, fertilizer accuracy |
| `src/validate_real.py` | Check on the 86 real Mysuru soil samples against taluk crop areas |
| `src/fertilizer.py` | Module 3: fertilizer calculation |
| `src/recommender.py` | Modules 4 and 6: SHAP, LIME, integration |
| `data/raw/` | 86 real Soil Health Card samples (Mysuru 2024-25) and NASA POWER downloads |
| `data/reference/` | Crop profiles, fertilizer doses, stage splits, STCR equation table, each with sources |
| `data/processed/` | Seasonal weather, generated dataset, overlap summary |
| `models/` | Saved final model, metadata (thresholds, ranges), SHAP/LIME background sample |
| `reports/` | Model comparison, confusion matrices, reliability diagram, testing report, datasheet, crop evidence matrix |

## Important

The training data is **generated from documented sources**. It is not field-recorded crop data: see `reports/dataset_datasheet.md`. Recommendations are advisory.
