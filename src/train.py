"""Entraînement, comparaison aux références et calcul des scores."""
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from .config import MODELS, PROC, WET_THRESHOLD_MM as WET
from .features import FEATS, build

PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


def split(df, frac=0.8, embargo_days=7):
    """Découpage dans le temps, avec une pause pour éviter que les décalages débordent."""
    cut = df["date"].sort_values().iloc[int(len(df) * frac)]
    train = df[df["date"] < cut - pd.Timedelta(days=embargo_days)]
    return train, df[df["date"] >= cut], cut


def climatology(train, test):
    t = (train.assign(wet=(train.obs_rain >= WET).astype(float))
         .groupby(["city", "month"])
         .agg(c_p=("wet", "mean"), c_rain=("obs_rain", "mean"), c_tmax=("obs_tmax", "mean"))
         .reset_index())
    return test.merge(t, on=["city", "month"], how="left")


def run(proc=PROC, models=MODELS):
    meta = json.loads((proc / "meta.json").read_text())
    df = build(pd.read_csv(proc / "dataset.csv"))
    tr, te, cut = split(df)
    te = climatology(tr, te)

    clf = LGBMClassifier(**PARAMS).fit(tr[FEATS], tr.obs_rain >= WET)
    wet = tr[tr.obs_rain >= WET]
    reg = LGBMRegressor(**PARAMS).fit(wet[FEATS], np.log1p(wet.obs_rain))
    reg_t = LGBMRegressor(**PARAMS).fit(tr[FEATS], tr.obs_tmax - tr.fc_tmax)  # correction du biais

    te["pred_p"] = clf.predict_proba(te[FEATS])[:, 1]
    te["pred_rain"] = te.pred_p * np.expm1(reg.predict(te[FEATS])).clip(0)
    te["pred_tmax"] = te.fc_tmax + reg_t.predict(te[FEATS])

    y = (te.obs_rain >= WET).astype(int)
    brier = lambda p: float(np.mean((p - y) ** 2))
    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    skill = lambda m, ref: float(1 - m / ref)
    b = {"model": brier(te.pred_p), "raw": brier((te.fc_rain >= WET).astype(float)), "clim": brier(te.c_p)}
    r = {"model": mae(te.pred_rain, te.obs_rain), "raw": mae(te.fc_rain, te.obs_rain), "clim": mae(te.c_rain, te.obs_rain)}
    t = {"model": mae(te.pred_tmax, te.obs_tmax), "raw": mae(te.fc_tmax, te.obs_tmax), "clim": mae(te.c_tmax, te.obs_tmax)}
    imp = pd.Series(clf.feature_importances_, index=FEATS).sort_values(ascending=False)
    metrics = {
        "source": meta["source"], "n_train": len(tr), "n_test": len(te),
        "test_start": str(cut.date()),
        "rain_occurrence_brier": {**b, "skill_vs_clim": skill(b["model"], b["clim"]), "skill_vs_raw": skill(b["model"], b["raw"])},
        "rain_amount_mae": {**r, "skill_vs_clim": skill(r["model"], r["clim"]), "skill_vs_raw": skill(r["model"], r["raw"])},
        "tmax_mae": {**t, "skill_vs_clim": skill(t["model"], t["clim"]), "skill_vs_raw": skill(t["model"], t["raw"])},
        "top_features": imp.head(8).astype(int).to_dict(),
    }
    models.mkdir(parents=True, exist_ok=True)
    (models / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    joblib.dump({"clf": clf, "reg": reg, "reg_t": reg_t}, models / "models.joblib")
    te.to_csv(proc / "predictions.csv", index=False)
    return metrics
