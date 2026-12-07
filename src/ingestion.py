"""Couche bronze : récupération des prévisions passées et des observations (Open-Meteo)."""
import json
import time

import pandas as pd
import requests

from .config import CITIES, PROC, RAW, TZ

FC_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OBS_URL = "https://archive-api.open-meteo.com/v1/archive"
FC_MAP = {
    "temperature_2m_max": "fc_tmax", "temperature_2m_min": "fc_tmin",
    "precipitation_sum": "fc_rain", "relative_humidity_2m_mean": "fc_humidity",
    "surface_pressure_mean": "fc_pressure", "wind_speed_10m_max": "fc_wind",
}
OBS_MAP = {"temperature_2m_max": "obs_tmax", "temperature_2m_min": "obs_tmin",
           "precipitation_sum": "obs_rain"}


def _get(url, params, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def year_ranges(start, end):
    s, e, out = pd.Timestamp(start), pd.Timestamp(end), []
    while s <= e:
        stop = min(pd.Timestamp(s.year, 12, 31), e)
        out.append((s.date().isoformat(), stop.date().isoformat()))
        s = stop + pd.Timedelta(days=1)
    return out


def fetch_city(name, start, end):
    lat, lon, _ = CITIES[name]
    parts = []
    for a, b in year_ranges(start, end):
        base = dict(latitude=lat, longitude=lon, start_date=a, end_date=b, timezone=TZ)
        fc = _get(FC_URL, {**base, "daily": ",".join(FC_MAP)})["daily"]
        ob = _get(OBS_URL, {**base, "daily": ",".join(OBS_MAP)})["daily"]
        f = pd.DataFrame(fc).rename(columns={"time": "date", **FC_MAP})
        o = pd.DataFrame(ob).rename(columns={"time": "date", **OBS_MAP})
        parts.append(f.merge(o, on="date", how="inner"))
    return pd.concat(parts, ignore_index=True)


def build_dataset(start, end):
    frames = []
    for name, (lat, lon, elev) in CITIES.items():
        print(f"Téléchargement : {name}")
        df = fetch_city(name, start, end)
        df.insert(1, "city", name)
        df["lat"], df["lon"], df["elev"] = lat, lon, elev
        df.to_csv(RAW / f"{name}.csv", index=False)  # bronze : copie telle quelle
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROC / "dataset.csv", index=False)
    (PROC / "meta.json").write_text(json.dumps(
        {"source": "open-meteo", "start": start, "end": end}))
    print(f"{len(out)} lignes écrites dans {PROC / 'dataset.csv'}")
