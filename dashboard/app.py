"""Tableau de bord Streamlit : streamlit run dashboard/app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC, MODELS = ROOT / "data" / "processed", ROOT / "models"
RAIN, HEAT, GREY = "#1F8FBF", "#D6403A", "#8FA3AD"

st.set_page_config(page_title="Météo Bénin", page_icon="🌦", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem;max-width:1200px}</style>", unsafe_allow_html=True)

if not (PROC / "predictions.csv").exists():
    st.title("Météo Bénin")
    st.error("Aucun résultat trouvé. Lancez d'abord : `python -m src.pipeline demo` "
             "(ou `fetch` puis `train` avec les vraies données).")
    st.stop()


@st.cache_data
def load():
    p = pd.read_csv(PROC / "predictions.csv", parse_dates=["date"])
    d = pd.read_csv(PROC / "dataset.csv", parse_dates=["date"])
    return (p, d, json.loads((MODELS / "metrics.json").read_text()),
            json.loads((PROC / "meta.json").read_text()))


pred, data, M, meta = load()
pred["wet"] = (pred.obs_rain >= 1).astype(int)

st.title("Prédiction météo au Bénin")
st.caption("Correction statistique des prévisions d'un modèle physique par apprentissage automatique")
if meta["source"] == "synthetic":
    st.warning("Données FICTIVES de démonstration : les scores ci-dessous n'ont aucune valeur scientifique.")

t1, t2, t3, t4, t5 = st.tabs(["Prévision", "Performance du modèle", "Climat", "Santé du pipeline", "Méthodologie"])

with t1:
    city = st.selectbox("Ville", sorted(pred.city.unique()))
    d = pred[pred.city == city].tail(30)
    st.caption("Les 30 derniers jours de la période de test (le modèle ne les a jamais vus).")
    c1, c2 = st.columns(2)
    f = go.Figure()
    f.add_scatter(x=d.date, y=d.obs_tmax, name="Observée", line=dict(color="#222", width=3))
    f.add_scatter(x=d.date, y=d.fc_tmax, name="Prévision brute", line=dict(color=GREY, dash="dot"))
    f.add_scatter(x=d.date, y=d.pred_tmax, name="Corrigée", line=dict(color=HEAT, width=2))
    f.update_layout(title="Température maximale (°C)", height=360, margin=dict(t=50, b=10), legend=dict(orientation="h"))
    c1.plotly_chart(f, width="stretch")
    g = go.Figure()
    g.add_bar(x=d.date, y=d.obs_rain, name="Observée", marker_color="#222")
    g.add_bar(x=d.date, y=d.fc_rain, name="Prévision brute", marker_color=GREY)
    g.add_bar(x=d.date, y=d.pred_rain, name="Corrigée (espérance)", marker_color=RAIN)
    g.add_scatter(x=d.date, y=d.pred_p * 100, name="Proba. de pluie (%)", yaxis="y2", line=dict(color=HEAT))
    g.update_layout(title="Pluie (mm) et probabilité de pluie", barmode="group", height=360,
                    margin=dict(t=50, b=10), legend=dict(orientation="h"),
                    yaxis2=dict(overlaying="y", side="right", range=[0, 100], showgrid=False))
    c2.plotly_chart(g, width="stretch")

with t2:
    b, r, t = M["rain_occurrence_brier"], M["rain_amount_mae"], M["tmax_mae"]
    a, bb, c = st.columns(3)
    a.metric("Pluie oui/non : gain vs climatologie", f"{b['skill_vs_clim']:+.1%}")
    bb.metric("Pluie oui/non : gain vs prévision brute", f"{b['skill_vs_raw']:+.1%}")
    c.metric("Température max : gain vs prévision brute", f"{t['skill_vs_raw']:+.1%}")
    st.caption(f"Test sur {M['n_test']:,} cas à partir du {M['test_start']} · entraînement sur {M['n_train']:,} cas. "
               "Un gain positif signifie que le modèle fait mieux que la référence.".replace(",", " "))
    cols = st.columns(3)
    for col, (title, s, unit) in zip(cols, [("Score de Brier (pluie oui/non)", b, ""),
                                           ("Erreur moyenne sur la pluie", r, " mm"),
                                           ("Erreur moyenne sur Tmax", t, " °C")]):
        fig = go.Figure(go.Bar(x=["Modèle", "Prévision brute", "Climatologie"],
                               y=[s["model"], s["raw"], s["clim"]], marker_color=[RAIN, GREY, "#C9D3D8"],
                               text=[f"{s[k]:.2f}" for k in ("model", "raw", "clim")], textposition="outside"))
        fig.update_layout(title=title + (f" ({unit.strip()})" if unit else ""), height=320, margin=dict(t=50, b=10),
                          yaxis=dict(rangemode="tozero"))
        col.plotly_chart(fig, width="stretch")
    left, right = st.columns(2)
    pred["bin"] = pd.cut(pred.pred_p, np.linspace(0, 1, 11), include_lowest=True)
    rel = pred.groupby("bin", observed=True).agg(p=("pred_p", "mean"), o=("wet", "mean"), n=("wet", "size")).reset_index()
    fr = go.Figure()
    fr.add_scatter(x=[0, 1], y=[0, 1], name="Idéal", line=dict(color=GREY, dash="dash"))
    fr.add_scatter(x=rel.p, y=rel.o, name="Modèle", mode="lines+markers", line=dict(color=RAIN, width=3))
    fr.update_layout(title="Fiabilité : quand le modèle annonce X %, pleut-il X % du temps ?", height=360,
                     xaxis_title="Probabilité annoncée", yaxis_title="Fréquence observée", margin=dict(t=50, b=10))
    left.plotly_chart(fr, width="stretch")
    mm = pred.assign(model=(pred.pred_tmax - pred.obs_tmax).abs(), raw=(pred.fc_tmax - pred.obs_tmax).abs(),
                     clim=(pred.c_tmax - pred.obs_tmax).abs()).groupby("month")[["model", "raw", "clim"]].mean()
    fm = go.Figure()
    for k, lab, col in [("model", "Modèle", RAIN), ("raw", "Prévision brute", GREY), ("clim", "Climatologie", "#C9D3D8")]:
        fm.add_scatter(x=mm.index, y=mm[k], name=lab, line=dict(color=col, width=3 if k == "model" else 2))
    fm.update_layout(title="Erreur sur Tmax selon le mois (°C)", height=360, xaxis_title="Mois", margin=dict(t=50, b=10))
    right.plotly_chart(fm, width="stretch")
    st.caption("Variables les plus utilisées par le modèle de pluie : " + ", ".join(M["top_features"]))

with t3:
    city = st.selectbox("Ville ", sorted(data.city.unique()), key="clim")
    x = data[data.city == city].assign(year=lambda z: z.date.dt.year, m=lambda z: z.date.dt.month)
    rain = x.groupby(["year", "m"]).obs_rain.sum().groupby("m").mean()
    temp = x.groupby("m").obs_tmax.mean()
    fc = go.Figure()
    fc.add_bar(x=rain.index, y=rain.values, name="Pluie moyenne du mois (mm)", marker_color=RAIN)
    fc.add_scatter(x=temp.index, y=temp.values, name="Tmax moyenne (°C)", yaxis="y2", line=dict(color=HEAT, width=3))
    fc.update_layout(title=f"{city} : normales mensuelles sur la période disponible", height=400, xaxis_title="Mois",
                     legend=dict(orientation="h"), yaxis2=dict(overlaying="y", side="right", showgrid=False))
    st.plotly_chart(fc, width="stretch")

with t4:
    last = data.date.max()
    a, b2, c = st.columns(3)
    a.metric("Dernière date de données", str(last.date()))
    b2.metric("Âge des données", f"{(pd.Timestamp.today().normalize() - last).days} jours")
    c.metric("Lignes", f"{len(data):,}".replace(",", " "))
    miss = (data.isna().mean() * 100).round(2).rename("Valeurs manquantes (%)").to_frame()
    st.dataframe(miss, width="stretch")
    st.caption(f"Source des données : {meta['source']}.")

with t5:
    st.markdown((ROOT / "docs" / "METHODOLOGIE.md").read_text(encoding="utf-8"))
