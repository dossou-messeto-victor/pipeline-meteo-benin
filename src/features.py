"""Couche gold : variables explicatives. Seules des observations des jours PASSÉS sont utilisées."""
import numpy as np
import pandas as pd

FEATS = ["fc_tmax", "fc_tmin", "fc_rain", "fc_humidity", "fc_pressure", "fc_wind",
         "doy_sin", "doy_cos", "month", "lat", "lon", "elev",
         "rain_lag1", "rain_3d", "rain_7d", "tmax_lag1", "tmax_7d"]


def build(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = df["date"].dt.month
    g = df.groupby("city")
    past_rain, past_tmax = g["obs_rain"].shift(1), g["obs_tmax"].shift(1)  # décalage = pas de fuite
    df["rain_lag1"], df["tmax_lag1"] = past_rain, past_tmax
    roll = lambda s, k, f: s.groupby(df["city"]).transform(lambda x: getattr(x.rolling(k, min_periods=k), f)())
    df["rain_3d"], df["rain_7d"] = roll(past_rain, 3, "sum"), roll(past_rain, 7, "sum")
    df["tmax_7d"] = roll(past_tmax, 7, "mean")
    need = ["rain_7d", "tmax_7d", "obs_rain", "obs_tmax", "fc_rain", "fc_tmax"]
    return df.dropna(subset=need).reset_index(drop=True)
