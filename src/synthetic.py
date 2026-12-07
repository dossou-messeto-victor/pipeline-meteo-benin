"""Jeu de données FICTIF pour tester le pipeline sans connexion. Ne pas interpréter les scores."""
import json

import numpy as np
import pandas as pd

from .config import CITIES, PROC


def make(start="2018-01-01", end="2025-12-31", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    doy, n, rows = dates.dayofyear.values, len(dates), []
    for city, (lat, lon, elev) in CITIES.items():
        north = (lat - 6.3) / 4.0
        s1 = np.exp(-((doy - 165) / 40) ** 2)
        s2 = np.exp(-((doy - 285) / 35) ** 2)
        sn = np.exp(-((doy - 235) / 55) ** 2)
        season = (1 - north) * (s1 + 0.6 * s2) + north * 1.1 * sn
        p = np.clip(0.05 + 0.65 * season, 0, 0.9)
        rain = np.where(rng.random(n) < p, rng.gamma(0.9, 9, n) * (0.5 + season), 0).round(1)
        tmax = (30 + 2 * np.cos(2 * np.pi * (doy - 60) / 365) + 1.2 * north
                - 0.05 * np.minimum(rain, 30) + rng.normal(0, 0.9, n))
        tmin = tmax - 7 + rng.normal(0, 0.8, n)
        hit = rng.random(n) < 0.65
        fc_rain = np.where(hit, rain * rng.uniform(0.3, 0.9, n), 0)
        fc_rain += np.where(rng.random(n) < 0.12 * (season + 0.2), rng.gamma(1, 4, n), 0)
        rows.append(pd.DataFrame({
            "date": dates, "city": city,
            "fc_tmax": tmax + 0.8 + rng.normal(0, 1.1, n),
            "fc_tmin": tmin + 0.3 + rng.normal(0, 1.0, n),
            "fc_rain": fc_rain.round(1),
            "fc_humidity": 60 + 25 * season + rng.normal(0, 6, n),
            "fc_pressure": 1010 + rng.normal(0, 2, n),
            "fc_wind": 12 + rng.normal(0, 3, n).clip(-8),
            "obs_tmax": tmax, "obs_tmin": tmin, "obs_rain": rain,
            "lat": lat, "lon": lon, "elev": elev}))
    return pd.concat(rows, ignore_index=True)


def save(df, proc=PROC):
    proc.mkdir(parents=True, exist_ok=True)
    df.to_csv(proc / "dataset.csv", index=False)
    (proc / "meta.json").write_text(json.dumps({"source": "synthetic"}))
