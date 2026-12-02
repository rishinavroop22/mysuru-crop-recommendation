# Dataset datasheet: `mysuru_crop_dataset.csv`

## Summary

| Item | Value |
|---|---|
| Rows | 12,000 (500 per crop) |
| Crops | 24 |
| Features | N, P, K, pH, temperature, humidity, rainfall, season, irrigation |
| Generator | `src/generate_dataset.py`, seed 42 (rebuilds exactly) |
| Nature | Generated from documented sources. **Not** field-recorded crop data. |

## Columns

| Column | Unit | Origin |
|---|---|---|
| N | kg N/ha (available N, alkaline KMnO4) | Real Mysuru Soil Health Card sample, +-5 % noise |
| P | kg P/ha, elemental (Olsen / Bray) | Real sample, +-10 % noise |
| K | kg K/ha, elemental (NH4OAc) | Real sample, +-10 % noise |
| pH | 1:2.5 soil-water | Real sample, +-0.15 noise |
| temperature | deg C, season mean | NASA POWER T2M, real season of one year 2000-2024 |
| humidity | %, season mean | NASA POWER RH2M |
| rainfall | mm, season total | NASA POWER PRECTOTCORR x days in month |
| season | Kharif (Jun-Sep), Rabi (Oct-Jan), Summer (Feb-May), Whole year | Crop profile |
| irrigation | Irrigated / Rainfed | Crop profile irrigated share |
| crop | label | The profile the record was generated for |
| weather_point, weather_year | | Traceability of the weather row |
| n_suitable_crops, also_suitable | | Overlap check (not model inputs) |

## Sources

* **Soil**: 86 samples, 11 locations, Mysuru, cycle 2024-25, read from the Soil Health Card portal (soilhealth.dac.gov.in/slusi-visualisation) by clicking map points. File: `data/raw/mysuru_soil_samples_2024-25.csv`, raw copy `data/raw/shc_portal_popups_2024-25.txt`.
* **Weather**: NASA POWER monthly API, community AG, 2000-2024, points 12.30N 76.64E (Zone 6) and 12.31N 76.29E (Zone 7).
* **Crop requirements**: `data/reference/crop_profiles.csv`. Seasons and Zone 7 shares from the ICAR District Agriculture Contingency Plan (Mysore, 2011) and the PMKSY District Irrigation Plan, Mysuru (2016; season-wise and taluk-wise crop areas for 2011-12). Zone 7 share = area in HD Kote, Hunsur and Piriyapatna taluks / district area. pH ranges from FAO ECOCROP optimal ranges. Fertility demand and irrigation share are project assumptions based on the UAS Bangalore Package of Practices (maize irrigation share 0.1 from the PMKSY rainfed area). The `verified` column shows which values still need checking against the source page.

## Generation rule (per record of crop C)

1. Draw a real soil sample with noise. Accept it only if the pH is inside C's range and P/K meet C's fertility demand (high: neither P nor K Low; moderate: not both Low; low: any).
2. Choose one of C's seasons, a point (Zone 7 with C's zone share), and a random year. Copy that real season's weather.
3. Irrigation = Irrigated with probability equal to C's irrigated share.
4. Label = C.

## Overlap check

Every record is tested against all 24 profiles. Only **0.8 %** of records fit their own crop alone; the median record fits **8** crops (see `data/processed/overlap_summary.csv`). This is a real property of Mysuru conditions: the same soil and season support several crops. It is why exact-match accuracy is modest and why the app shows the top three crops.

## Known limitations

* The link between soil, weather and crop comes from references, not farm records.
* Soil N in Mysuru is almost always Low (82 of 86 samples), so N carries little information for crop choice. It mainly drives the fertilizer dose.
* All weather comes from two NASA POWER grid points, which are coarse (about 50 km).
