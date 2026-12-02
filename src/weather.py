"""Seasonal weather for Mysuru from NASA POWER monthly data (2000-2024).

Each row of the output is one real season of one year at one point:
mean temperature (deg C), mean relative humidity (%), total rainfall (mm).
"""
import calendar
import io

import pandas as pd

from .config import PROCESSED, RAW, SEASONS, WEATHER_POINTS

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def read_power(point: str) -> pd.DataFrame:
    """Return a long table: year, month, T2M, RH2M, PRECTOTCORR (mm/day)."""
    text = (RAW / f"nasa_power_monthly_{point}.csv").read_text()
    body = text.split("-END HEADER-")[1].strip()
    df = pd.read_csv(io.StringIO(body))
    long = df.melt(id_vars=["PARAMETER", "YEAR"], value_vars=MONTHS, var_name="mon", value_name="value")
    long["month"] = long["mon"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    wide = long.pivot_table(index=["YEAR", "month"], columns="PARAMETER", values="value").reset_index()
    wide = wide.rename(columns={"YEAR": "year"})
    if (wide[["T2M", "RH2M", "PRECTOTCORR"]] == -999).any().any():
        raise ValueError(f"Missing values (-999) in NASA POWER data for {point}")
    wide["rain_mm"] = [r * calendar.monthrange(int(y), int(m))[1]
                       for r, y, m in zip(wide.PRECTOTCORR, wide.year, wide.month)]
    return wide


def seasonal_table() -> pd.DataFrame:
    rows = []
    for point in WEATHER_POINTS:
        w = read_power(point)
        for season, months in SEASONS.items():
            for year in sorted(w.year.unique()):
                # Rabi runs Oct-Jan: January belongs to the following calendar year
                sel = []
                for m in months:
                    y = year + 1 if (season == "Rabi" and m == 1) else year
                    sel.append(w[(w.year == y) & (w.month == m)])
                part = pd.concat(sel)
                if len(part) != len(months):
                    continue  # incomplete season at the end of the record
                rows.append({
                    "point": point, "season": season, "year": int(year),
                    "temperature": round(part.T2M.mean(), 2),
                    "humidity": round(part.RH2M.mean(), 2),
                    "rainfall": round(part.rain_mm.sum(), 1),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = seasonal_table()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    t.to_csv(PROCESSED / "mysuru_seasonal_weather.csv", index=False)
    print(t.groupby(["point", "season"])[["temperature", "humidity", "rainfall"]].agg(["min", "mean", "max"]).round(1))
