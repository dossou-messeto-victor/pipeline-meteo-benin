"""
Dashboard Streamlit : Modélisation météorologique par apprentissage automatique (Bénin).
Auteur : DOSSOU Mèsseto Victor (ENSGMM).   Lancement : streamlit run dashboard/app.py
"""
from __future__ import annotations

import io
from datetime import timedelta
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from scipy import stats

try:
    from statsmodels.stats.stattools import durbin_watson
    from statsmodels.tsa.stattools import adfuller
except ImportError:
    adfuller = durbin_watson = None

# ======================= CONFIGURATION =======================
AUTHOR = "DOSSOU Mèsseto Victor"
HERE = Path(__file__).resolve().parent
CSS_FILE = HERE / "style.css"

# Fichier par défaut
_CANDIDATES = [HERE.parent / "data" / "processed" / "dataset.csv",
               HERE / "data" / "processed" / "dataset.csv",
               Path.cwd() / "data" / "processed" / "dataset.csv"]
DEFAULT_CSV = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
MODELS_PKL = DEFAULT_CSV.parents[2] / "models" / "models.joblib"

COL = dict(date="date", city="city",
           obs_tmax="obs_tmax", raw_tmax="fc_tmax", pred_tmax="pred_tmax",
           obs_rain="obs_rain", raw_rain="fc_rain", pred_rain="pred_rain", pred_p="pred_p",
           clim_tmax="c_tmax", clim_rain="c_rain", clim_p="c_p")
REQUIRED = ["date", "city", "obs_tmax", "raw_tmax", "pred_tmax", "obs_rain", "raw_rain", "pred_rain", "pred_p"]
WET_MM = 1.0
ALL = "Toutes les villes"  # MODIFICATION : Option globale

NAVY, ROYAL, SKY, GREY, LIGHT, RED, GREEN = "#0B1F3A", "#1F4FD8", "#5B8DEF", "#6B7A90", "#C9D3E6", "#D6403A", "#12A150"
MONTHS = ["Janv.", "Févr.", "Mars", "Avr.", "Mai", "Juin", "Juil.", "Août", "Sept.", "Oct.", "Nov.", "Déc."]
# =============================================================

st.set_page_config(page_title="Météo Bénin · ENSGMM", page_icon="🌦", layout="wide")
if CSS_FILE.exists():
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def read_csv_bytes(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_default(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def prepare(raw: pd.DataFrame):
    df = raw.rename(columns={v: k for k, v in COL.items()}).copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return pd.DataFrame(), [COL[c] for c in missing], False

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["city"] = df["city"].astype(str).str.strip()
    for c in df.columns:
        if c not in ("date", "city"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=REQUIRED).sort_values(["city", "date"]).reset_index(drop=True)
    if df.empty:
        return df, [], False

    df["month"] = df.date.dt.month
    df["wet"] = (df.obs_rain >= WET_MM).astype(int)

    fallback = dict(clim_tmax=df.groupby(["city", "month"]).obs_tmax.transform("mean"),
                    clim_rain=df.groupby(["city", "month"]).obs_rain.transform("mean"),
                    clim_p=df.groupby(["city", "month"]).wet.transform("mean"))
    computed = False
    for c, s in fallback.items():
        if c in df.columns:
            df[c] = df[c].fillna(s)
        else:
            df[c], computed = s, True

    df["res"] = df.obs_tmax - df.pred_tmax
    df["res_raw"] = df.obs_tmax - df.raw_tmax
    return df, [], computed


def scores(d: pd.DataFrame) -> dict:
    y = d.wet
    bs = lambda p: float(np.mean((p - y) ** 2))
    mae = lambda a, o: float(np.mean(np.abs(a - o)))
    gain = lambda m, r: (1 - m / r) if r > 0 else np.nan
    b = dict(model=bs(d.pred_p), raw=bs((d.raw_rain >= WET_MM).astype(float)), clim=bs(d.clim_p))
    t = dict(model=mae(d.pred_tmax, d.obs_tmax), raw=mae(d.raw_tmax, d.obs_tmax), clim=mae(d.clim_tmax, d.obs_tmax))
    r = dict(model=mae(d.pred_rain, d.obs_rain), raw=mae(d.raw_rain, d.obs_rain), clim=mae(d.clim_rain, d.obs_rain))
    return dict(brier=b, tmax=t, rain=r, g_clim=gain(b["model"], b["clim"]), g_raw=gain(b["model"], b["raw"]),
                t_raw=gain(t["model"], t["raw"]), t_clim=gain(t["model"], t["clim"]))


def persistence_frame(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("date").copy()
    consecutive = d.date.diff().dt.days.eq(1)
    d["p_tmax"] = d.obs_tmax.shift(1)
    d["p_wet"] = d.wet.shift(1)
    return d[consecutive].dropna(subset=["p_tmax", "p_wet"])


def importance_table(df: pd.DataFrame, feats: list, use_model: bool):
    if use_model and MODELS_PKL.exists():
        try:
            import joblib
            b = joblib.load(MODELS_PKL)["clf"].booster_
            s = pd.Series(b.feature_importance("gain"), index=b.feature_name(), dtype=float)
            if s.sum() > 0:
                return (s / s.sum()).sort_values(ascending=False), "gain LightGBM"
        except Exception:
            pass
    if feats:
        s = df[feats].apply(lambda c: abs(c.corr(df.wet, method="spearman"))).fillna(0)
        if s.sum() > 0:
            return (s / s.sum()).sort_values(ascending=False), "proxy : |corrélation de Spearman| avec la pluie"
    return pd.Series(dtype=float), ""


num = lambda x, k=3: "n/d" if x is None or pd.isna(x) else f"{x:.{k}f}".replace(".", ",")
pct = lambda x, k=1: "n/d" if x is None or pd.isna(x) else f"{x * 100:+.{k}f} %".replace(".", ",")
tone = lambda x: "neutral" if x is None or pd.isna(x) else ("pos" if x > 0 else "neg" if x < 0 else "neutral")
lab = lambda c: COL.get(c, c)


def kpi(label: str, value: str, sub: str, t: str = "neutral"):
    st.markdown(f'<div class="kpi-card {t}"><div class="kpi-label">{escape(label)}</div>'
                f'<div class="kpi-value {t}">{escape(value)}</div><div class="kpi-sub">{escape(sub)}</div></div>',
                unsafe_allow_html=True)


def live_badge(label: str, sub: str):
    html = ("""<style>body{margin:0;font-family:Inter,system-ui,sans-serif}
    .b{display:flex;align-items:center;justify-content:flex-end;gap:10px;height:56px;color:#0B1F3A;font-weight:700;font-size:13px}
    .d{width:12px;height:12px;border-radius:50%;background:#D6403A;animation:p 1.4s infinite}
    @keyframes p{0%{opacity:1;box-shadow:0 0 0 0 rgba(214,64,58,.55)}50%{opacity:.35}70%{box-shadow:0 0 0 11px rgba(214,64,58,0)}100%{opacity:1;box-shadow:0 0 0 0 rgba(214,64,58,0)}}
    small{display:block;font-weight:500;color:#6B7A90}
    @media (prefers-reduced-motion:reduce){.d{animation:none}}</style>
    <div class="b"><span class="d"></span><div>__L__<small>__S__</small><small id="t"></small></div></div>
    <script>const t=document.getElementById('t');
    const k=()=>{t.textContent=new Date().toLocaleString('fr-FR',{dateStyle:'medium',timeStyle:'medium'})};
    k();setInterval(k,1000);</script>""").replace("__L__", escape(label)).replace("__S__", escape(sub))
    try:
        components.html(html, height=64)
    except Exception:
        st.markdown(f'<div class="live-css"><span class="live-dot"></span>{escape(label)}</div>', unsafe_allow_html=True)


def style(fig, title, h=400):
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=NAVY)), height=h,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Roboto, sans-serif", color=NAVY),
                      margin=dict(t=56, l=12, r=12, b=12), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#E3E9F4", zeroline=False)
    fig.update_yaxes(gridcolor="#E3E9F4", zeroline=False)
    return fig


def bars(labels, values, colors, title, unit, h=380):
    f = go.Figure(go.Bar(x=labels, y=values, marker_color=colors,
                         text=[num(v, 2) for v in values], textposition="outside"))
    f.update_yaxes(title_text=unit, rangemode="tozero")
    return style(f, title, h)


def show(fig):
    st.plotly_chart(fig, width="stretch")


with st.sidebar:
    st.markdown(f'<div class="logo"><div class="logo-mark">DV</div><div class="logo-text">{escape(AUTHOR)}'
                '<small>ENSGMM · Génie Mathématique et Modélisation</small></div></div><div class="side-sep"></div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader("Importer un fichier CSV", type=["csv"],
                                help="Mêmes colonnes que dataset.csv (voir le dictionnaire COL dans app.py). "
                                     "Sans import, le fichier par défaut est utilisé.")

raw, source = None, ""
try:
    if uploaded is not None:
        raw, source = read_csv_bytes(uploaded.getvalue()), f"Fichier importé : {uploaded.name}"
    elif DEFAULT_CSV.exists():
        raw, source = read_default(str(DEFAULT_CSV), DEFAULT_CSV.stat().st_mtime), f"Fichier par défaut : {DEFAULT_CSV.name}"
except Exception as exc:
    st.error(f"Impossible de lire le fichier : {exc}")
    st.stop()

if raw is None or raw.empty:
    st.info(f"Aucune donnée disponible. Placez `dataset.csv` dans `{DEFAULT_CSV.parent}` "
            "ou importez un CSV depuis la barre latérale.")
    st.stop()

data, missing, clim_computed = prepare(raw)
if missing:
    st.error(f"Colonnes manquantes : {missing}. Adaptez le dictionnaire COL en haut de app.py "
             "ou vérifiez votre fichier.")
    st.stop()
if data.empty:
    st.warning("Le fichier ne contient aucune ligne exploitable (dates ou valeurs invalides).")
    st.stop()

with st.sidebar:
    # MODIFICATION : L'option ALL est proposée en premier
    city = st.selectbox("Ville", [ALL] + sorted(data.city.unique()))
    if st.button("Actualiser", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.caption(source)
    st.caption(f"Période : {data.date.min():%d/%m/%Y} → {data.date.max():%d/%m/%Y} · {len(data):,} lignes".replace(",", " "))

# MODIFICATION : on filtre seulement si ce n'est pas ALL
many = city == ALL
dc = data if many else data[data.city == city]

if dc.empty:
    st.warning("Aucune donnée pour cette ville.")
    st.stop()

h1, h2 = st.columns([4, 1.3])
h1.markdown('<div class="hero"><p class="hero-title">Modélisation Météorologique par Apprentissage Automatique</p>'
            f'<p class="hero-sub">Projet personnel de {escape(AUTHOR)} - Étudiant en Génie Mathématique</p></div>',
            unsafe_allow_html=True)
with h2:
    live_badge("En direct", "Fichier importé" if uploaded is not None else "Fichier par défaut")

if uploaded is not None:
    with st.expander("Aperçu des données importées", expanded=True):
        st.caption(f"{raw.shape[0]:,} lignes × {raw.shape[1]} colonnes".replace(",", " "))
        st.dataframe(raw, width="stretch", hide_index=True)
if clim_computed:
    st.markdown('<div class="warn-demo">La climatologie (colonnes c_tmax, c_rain, c_p) est absente du fichier : elle a été '
                'calculée comme la moyenne par ville et par mois des observations du fichier (référence optimiste, '
                'car elle inclut la période évaluée).</div>', unsafe_allow_html=True)

S, SA = scores(dc), scores(data)
k = st.columns(4)
with k[0]:
    kpi(f"Gain vs climatologie · {city}", pct(S["g_clim"]),
        f"Brier (pluie). Température : {pct(S['t_clim'])}" + ("" if many else f" · tous sites : {pct(SA['g_clim'])}"),
        tone(S["g_clim"]))
with k[1]:
    kpi(f"Gain vs prévision brute · {city}", pct(S["g_raw"]),
        f"Brier (pluie). Température (MAE) : {pct(S['t_raw'])}", tone(S["g_raw"]))
with k[2]:
    kpi("Score de Brier (proba. de pluie)", num(S["brier"]["model"]),
        f"Brute : {num(S['brier']['raw'])} · Climat. : {num(S['brier']['clim'])} (vert : bat la brute)",
        tone(S["g_raw"]))
with k[3]:
    kpi("MAE température max", f"{num(S['tmax']['model'], 2)} °C",
        f"Brute : {num(S['tmax']['raw'], 2)} °C · Climat. : {num(S['tmax']['clim'], 2)} °C (vert : bat la brute)",
        tone(S["t_raw"]))

st.write("")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Prévision", "Performance", "Modélisation mathématique",
                                        "Validation statistique", "Données"])

with tab1:
    lo, hi = dc.date.min().date(), dc.date.max().date()
    rng = st.date_input("Période affichée", value=(max(lo, hi - timedelta(days=90)), hi), min_value=lo, max_value=hi)
    a, b = (rng[0], rng[-1]) if isinstance(rng, (tuple, list)) and len(rng) else (rng, rng)
    d = dc[(dc.date.dt.date >= a) & (dc.date.dt.date <= b)]
    if d.empty:
        st.warning("Aucune donnée sur cette période.")
    else:
        if many:
            d = d.groupby("date", as_index=False)[["obs_tmax", "raw_tmax", "pred_tmax", "res", "res_raw"]].mean()
            st.caption("Toutes les villes : chaque point est la moyenne des villes pour la date. "
                       "Choisissez une ville dans la barre latérale pour la voir seule.")
        fig = go.Figure()
        fig.add_scatter(x=d.date, y=d.obs_tmax, name="Température observée", line=dict(color=NAVY, width=3))
        fig.add_scatter(x=d.date, y=d.raw_tmax, name="Prévision brute", line=dict(color=GREY, width=2, dash="dot"))
        fig.add_scatter(x=d.date, y=d.pred_tmax, name="Prévision corrigée (LightGBM)", line=dict(color=ROYAL, width=2.5))
        fig.update_yaxes(title_text="Tmax (°C)")
        fig.update_layout(hovermode="x unified")
        show(style(fig, f"{city} : température maximale", 440))

        fr = go.Figure()
        fr.add_bar(x=d.date, y=d.res, name="Résidu corrigé", marker_color=np.where(d.res >= 0, ROYAL, RED).tolist())
        fr.add_scatter(x=d.date, y=d.res_raw, name="Résidu brut", line=dict(color=GREY, width=1.5, dash="dot"))
        fr.add_hline(y=0, line_color=NAVY, line_width=1)
        fr.update_yaxes(title_text="Observé − prédit (°C)")
        fr.update_layout(hovermode="x unified")
        show(style(fr, "Résidus jour par jour (erreurs de prévision)", 340))
        c1, c2, c3 = st.columns(3)
        c1.metric("Biais moyen (corrigé)", f"{num(d.res.mean(), 2)} °C")
        c2.metric("RMSE (corrigé)", f"{num(np.sqrt((d.res ** 2).mean()), 2)} °C")
        c3.metric("RMSE (brute)", f"{num(np.sqrt((d.res_raw ** 2).mean()), 2)} °C")

with tab2:
    c1, c2, c3 = st.columns([1, 1, 0.9])
    lbl, clr = ["Modèle corrigé", "Prévision brute", "Climatologie"], [ROYAL, GREY, LIGHT]
    with c1:
        show(bars(lbl, [S["tmax"][x] for x in ("model", "raw", "clim")], clr, f"MAE température max · {city}", "MAE (°C)"))
    with c2:
        show(bars(lbl, [S["rain"][x] for x in ("model", "raw", "clim")], clr, f"MAE pluie journalière · {city}", "MAE (mm)"))
    with c3:
        n_wet = int(dc.wet.sum())
        pie = go.Figure(go.Pie(labels=["Jours de pluie", "Jours secs"], values=[n_wet, len(dc) - n_wet], hole=0.55,
                               marker=dict(colors=[ROYAL, LIGHT]), textinfo="label+percent", sort=False))
        show(style(pie, f"Jours de pluie vs secs · {city}", 380).update_layout(showlegend=False))

    if many:
        pc = []
        for c_name, g in dc.groupby("city"):
            sc = scores(g)
            pc.append(dict(Ville=c_name, Jours=len(g), **{"MAE Tmax modèle": sc["tmax"]["model"], "MAE Tmax brute": sc["tmax"]["raw"],
                                                          "MAE Tmax climat.": sc["tmax"]["clim"], "Brier modèle": sc["brier"]["model"],
                                                          "Gain vs brute (Brier)": sc["g_raw"], "Gain vs climat. (Brier)": sc["g_clim"]}))
        pc = pd.DataFrame(pc)
        fc_ = go.Figure()
        for col_, nm_, cl_ in (("MAE Tmax modèle", "Modèle corrigé", ROYAL), ("MAE Tmax brute", "Prévision brute", GREY),
                               ("MAE Tmax climat.", "Climatologie", LIGHT)):
            fc_.add_bar(x=pc.Ville, y=pc[col_], name=nm_, marker_color=cl_)
        fc_.update_layout(barmode="group")
        fc_.update_yaxes(title_text="MAE (°C)")
        show(style(fc_, "MAE température max par ville", 380))
        st.dataframe(pc.round(3), width="stretch", hide_index=True)

    st.markdown("#### Matrice de confusion (pluie)")
    thr = st.slider("Seuil de décision sur la probabilité prédite (pred_p)", 0.05, 0.95, 0.50, 0.05)
    yh, yt = (dc.pred_p >= thr).astype(int), dc.wet
    tp, fp = int(((yh == 1) & (yt == 1)).sum()), int(((yh == 1) & (yt == 0)).sum())
    fn, tn = int(((yh == 0) & (yt == 1)).sum()), int(((yh == 0) & (yt == 0)).sum())
    z = [[tp, fn], [fp, tn]]
    names = [["Vrais positifs", "Faux négatifs"], ["Faux positifs", "Vrais négatifs"]]
    txt = [[f"<b>{names[i][j]}</b><br>{z[i][j]} ({z[i][j] / max(len(dc), 1) * 100:.1f} %)" for j in range(2)] for i in range(2)]
    cm = go.Figure(go.Heatmap(z=z, x=["Pluie prévue", "Sec prévu"], y=["Pluie observée", "Sec observé"], text=txt,
                              texttemplate="%{text}", colorscale=[[0, "#EEF3FD"], [1, ROYAL]], showscale=False,
                              hovertemplate="%{y} / %{x} : %{z}<extra></extra>"))
    cm.update_yaxes(autorange="reversed")
    m1, m2 = st.columns([1.3, 1])
    with m1:
        show(style(cm, f"Matrice de confusion · {city} · seuil {thr:.2f}", 380))
    with m2:
        div = lambda x, y: x / y if y > 0 else np.nan
        prec, rec = div(tp, tp + fp), div(tp, tp + fn)
        f1 = div(2 * prec * rec, prec + rec) if not (pd.isna(prec) or pd.isna(rec)) else np.nan
        st.metric("Exactitude (accuracy)", num(div(tp + tn, len(dc)), 3))
        st.metric("Précision · Rappel", f"{num(prec, 3)} · {num(rec, 3)}")
        st.metric("Score F1", num(f1, 3))
        st.metric("Spécificité (jours secs bien prévus)", num(div(tn, tn + fp), 3))
    st.markdown('<div class="note-card"><b>Skill score.</b> Il mesure le gain relatif du modèle face à une référence simple : '
                '0 s\'il fait aussi bien, 1 s\'il est parfait, négatif s\'il fait moins bien. Sur la pluie, les nombreux '
                'jours secs tirent la MAE vers le bas : le score de Brier et la matrice de confusion sont plus informatifs.'
                '</div>', unsafe_allow_html=True)
    st.latex(r"SS=1-\frac{\mathrm{MAE}_{\text{modèle}}}{\mathrm{MAE}_{\text{référence}}}\qquad\qquad"
             r"BSS=1-\frac{BS_{\text{modèle}}}{BS_{\text{référence}}}")

with tab3:
    allc = st.toggle("Courbe de fiabilité sur toutes les villes", value=True, disabled=many)
    r = (data if (allc or many) else dc).copy()
    r["bin"] = pd.cut(r.pred_p, np.linspace(0, 1, 11), include_lowest=True)
    rel = r.groupby("bin", observed=True).agg(p=("pred_p", "mean"), o=("wet", "mean"), n=("wet", "size")).reset_index()
    ece = float((rel.n / rel.n.sum() * (rel.o - rel.p).abs()).sum()) if len(rel) else np.nan

    fr = make_subplots(specs=[[{"secondary_y": True}]])
    fr.add_bar(x=rel.p, y=rel.n, name="Effectif par classe", marker_color="rgba(107,122,144,.25)", width=0.07, secondary_y=True)
    fr.add_scatter(x=[0, 1], y=[0, 1], name="Calibration parfaite (y = x)", line=dict(color=GREY, dash="dash"), secondary_y=False)
    fr.add_scatter(x=rel.p, y=rel.o, name="Modèle", mode="lines+markers", line=dict(color=ROYAL, width=3),
                   marker=dict(size=9), secondary_y=False)
    fr.update_xaxes(title_text="Probabilité prédite", range=[0, 1])
    fr.update_yaxes(title_text="Fréquence réelle de pluie", range=[0, 1], secondary_y=False)
    fr.update_yaxes(title_text="Effectif", showgrid=False, secondary_y=True)
    show(style(fr, "Courbe de fiabilité (Reliability Diagram)", 420))
    st.caption(f"Erreur de calibration attendue (ECE) : {num(ece, 3)}. Proche de 0 = probabilités fiables. "
               "Au-dessus de la diagonale : le modèle sous-estime la pluie ; en dessous : il la surestime.")

    derived = {"month", "wet", "res", "res_raw", "date", "city"}
    feats = [c for c in data.select_dtypes("number").columns
             if c not in derived and not c.startswith(("obs_", "pred_", "clim_"))]
    imp, kind = importance_table(data, feats, use_model=uploaded is None)
    if imp.empty:
        st.info("Importance des variables indisponible (aucune variable d'entrée numérique exploitable).")
    else:
        top = imp.head(12)[::-1]
        fi = go.Figure(go.Bar(x=top.values * 100, y=[lab(i) for i in top.index], orientation="h",
                              text=[f"{v * 100:.1f} %" for v in top.values], textposition="outside",
                              marker=dict(color=top.values, colorscale=[[0, LIGHT], [0.5, SKY], [1, ROYAL]])))
        fi.update_xaxes(title_text=f"Importance relative (%) - {kind}")
        show(style(fi, "Importance des variables (Feature Importance)", 440))
        if kind.startswith("proxy"):
            st.caption("models.joblib introuvable (ou fichier importé) : l'importance affichée est un proxy statistique, "
                       "pas l'importance interne du modèle LightGBM.")

    st.markdown("#### Fonctions de perte et valeurs mesurées")
    eps = 1e-15
    p_c = np.clip(dc.pred_p.values, eps, 1 - eps)
    logloss = float(-np.mean(dc.wet.values * np.log(p_c) + (1 - dc.wet.values) * np.log(1 - p_c)))
    mse = float(np.mean(dc.res ** 2))
    l1, l2 = st.columns(2)
    with l1:
        st.caption("Classification (pluie oui/non) : log-perte")
        st.latex(r"\mathcal{L}_{\log}=-\frac1N\sum_{i=1}^{N}\Big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\Big]")
        st.metric(f"Log-loss mesurée · {city}", num(logloss, 4))
    with l2:
        st.caption("Régression (température) : erreur quadratique moyenne")
        st.latex(r"\mathcal{L}_{\mathrm{MSE}}=\frac1N\sum_{i=1}^{N}\big(y_i-\hat y_i\big)^2")
        st.metric(f"MSE mesurée · {city}", f"{num(mse, 3)} °C²")
    st.latex(r"F_M(x)=F_0+\nu\sum_{m=1}^{M}h_m(x),\qquad p_i=\sigma\big(F_M(x_i)\big)=\frac{1}{1+e^{-F_M(x_i)}}")

with tab4:
    res = dc.res.dropna()
    if len(res) < 10:
        st.warning("Trop peu de jours pour une validation statistique fiable (minimum 10).")
    mu, sd = float(res.mean()), float(res.std(ddof=1)) if len(res) > 1 else np.nan

    st.markdown("#### 1. Distribution des résidus")
    c1, c2 = st.columns([1.5, 1])
    with c1:
        fh = go.Figure()
        fh.add_histogram(x=res, histnorm="probability density", nbinsx=30, marker_color=SKY, opacity=0.75, name="Résidus")
        if sd and not pd.isna(sd) and sd > 0:
            xs = np.linspace(res.min(), res.max(), 200)
            fh.add_scatter(x=xs, y=stats.norm.pdf(xs, mu, sd), mode="lines", line=dict(color=RED, width=3),
                           name=f"Loi normale N({num(mu, 2)} ; {num(sd, 2)}²)")
        fh.update_xaxes(title_text="Résidu observé − prédit (°C)")
        fh.update_yaxes(title_text="Densité")
        show(style(fh, f"Histogramme des résidus · {city}", 400))
    with c2:
        rows = [("Moyenne (biais)", num(mu, 3)), ("Écart-type", num(sd, 3)),
                ("Asymétrie (skewness)", num(stats.skew(res), 3) if len(res) > 2 else "n/d"),
                ("Aplatissement (excès)", num(stats.kurtosis(res), 3) if len(res) > 3 else "n/d")]
        try:
            smp = res.sample(5000, random_state=0) if len(res) > 5000 else res
            sw = stats.shapiro(smp)
            rows.append(("Shapiro-Wilk (p-value)", num(sw.pvalue, 4)))
            jb = stats.jarque_bera(res)
            rows.append(("Jarque-Bera (p-value)", num(jb.pvalue, 4)))
            normal = sw.pvalue >= 0.05 and jb.pvalue >= 0.05
        except Exception:
            normal = None
        if durbin_watson is not None and len(res) > 3:
            rows.append(("Durbin-Watson (≈ 2 : pas d'autocorrélation)", num(float(durbin_watson(res.values)), 3)))
        st.dataframe(pd.DataFrame(rows, columns=["Statistique", "Valeur"]), width="stretch", hide_index=True)
        if normal is True:
            st.success("Les tests ne rejettent pas la normalité des résidus (seuil 5 %).")
        elif normal is False:
            st.warning("Normalité rejetée à 5 % : queues épaisses ou asymétrie probables (voir histogramme).")

    st.markdown("#### 2. Erreurs par mois et adéquation observé / prédit")
    c1, c2 = st.columns(2)
    with c1:
        dm = dc.assign(mois=dc.month.map(lambda m: MONTHS[int(m) - 1]))
        fb = px.box(dm, x="mois", y="res", color_discrete_sequence=[ROYAL], category_orders={"mois": MONTHS}, points="outliers")
        fb.add_hline(y=0, line_color=RED, line_dash="dash")
        fb.update_xaxes(title_text="Mois")
        fb.update_yaxes(title_text="Résidu (°C)")
        show(style(fb, "Distribution des erreurs par mois", 420))
    with c2:
        lo_, hi_ = float(min(dc.obs_tmax.min(), dc.pred_tmax.min())), float(max(dc.obs_tmax.max(), dc.pred_tmax.max()))
        fs = go.Figure()
        fs.add_scatter(x=dc.obs_tmax, y=dc.pred_tmax, mode="markers", name="Corrigée",
                       marker=dict(color=ROYAL, opacity=0.55, size=6))
        fs.add_scatter(x=dc.obs_tmax, y=dc.raw_tmax, mode="markers", name="Brute (cliquer pour afficher)",
                       marker=dict(color=GREY, opacity=0.4, size=5), visible="legendonly")
        fs.add_scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", name="y = x (prédiction parfaite)",
                       line=dict(color=RED, dash="dash", width=2))
        fs.update_xaxes(title_text="Observé (°C)")
        fs.update_yaxes(title_text="Prédit (°C)")
        show(style(fs, "Observé vs prédit", 420))
    ss_tot = float(((dc.obs_tmax - dc.obs_tmax.mean()) ** 2).sum())
    r2 = 1 - float((dc.res ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    slope, icpt = np.polyfit(dc.obs_tmax, dc.pred_tmax, 1) if len(dc) > 2 and dc.obs_tmax.nunique() > 1 else (np.nan, np.nan)
    st.caption(f"R² = {num(r2, 3)} · régression prédit = a·observé + b : a = {num(slope, 3)}, b = {num(icpt, 2)} "
               "(a = 1 et b = 0 : aucun biais systématique).")

    st.markdown("#### 3. Corrélation des variables d'entrée")
    base = [c for c in data.select_dtypes("number").columns
            if c not in {"month", "wet", "res", "res_raw"} and not c.startswith(("pred_", "clim_"))]
    base = [c for c in base if dc[c].nunique() > 1]
    default = [c for c in base if not c.startswith("obs_")][:11] + [c for c in base if c == "obs_tmax"]
    chosen = st.multiselect("Variables", base, default=default, format_func=lab)
    if len(chosen) >= 2:
        cor = dc[chosen].corr()
        cor.index = cor.columns = [lab(c) for c in cor.columns]
        fc = px.imshow(cor, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                       color_continuous_scale=[[0, RED], [0.5, "#FFFFFF"], [1, ROYAL]])
        fc.update_layout(coloraxis_colorbar=dict(title="r"))
        show(style(fc, f"Matrice de corrélation de Pearson · {city}", 520).update_layout(legend=None))
    else:
        st.info("Sélectionnez au moins deux variables numériques.")

    st.markdown("#### 4. Test de stationnarité de Dickey-Fuller augmenté (ADF)")
    st.latex(r"\Delta y_t=\alpha+\gamma\,y_{t-1}+\sum_{i=1}^{p}\delta_i\,\Delta y_{t-i}+\varepsilon_t,"
             r"\qquad H_0:\gamma=0\ \text{(racine unitaire, non stationnaire)}")
    if adfuller is None:
        st.info("Installez statsmodels pour afficher ce test : `pip install statsmodels`.")
    else:
        adf_rows = []
        if many:
            adf_series = [(f"Résidus · {c_name}", g.sort_values("date").res) for c_name, g in dc.groupby("city")]
        else:
            adf_series = [("Résidus du modèle (observé − prédit)", dc.sort_values("date").res),
                          ("Température observée", dc.sort_values("date").obs_tmax)]
        for name, serie in adf_series:
            s = serie.dropna()
            if len(s) < 20 or s.nunique() < 3:
                adf_rows.append(dict(Série=name, **{"Statistique ADF": "n/d", "p-value": "n/d", "Retards": "n/d",
                                                    "Observations": len(s), "Seuil 1 %": "n/d", "Seuil 5 %": "n/d",
                                                    "Seuil 10 %": "n/d", "Conclusion": "Série trop courte ou constante"}))
                continue
            try:
                stat, pv, lag, nobs, crit, _ = adfuller(s.values, autolag="AIC")
                adf_rows.append({"Série": name, "Statistique ADF": num(stat, 3), "p-value": num(pv, 4), "Retards": lag,
                                 "Observations": nobs, "Seuil 1 %": num(crit["1%"], 3), "Seuil 5 %": num(crit["5%"], 3),
                                 "Seuil 10 %": num(crit["10%"], 3),
                                 "Conclusion": "Stationnaire (H0 rejetée à 5 %)" if pv < 0.05 else "Non stationnaire (H0 non rejetée)"})
            except Exception as exc:
                adf_rows.append({"Série": name, "Conclusion": f"Test impossible : {exc}"})
        st.dataframe(pd.DataFrame(adf_rows), width="stretch", hide_index=True)
        st.caption("Des résidus stationnaires indiquent que l'erreur du modèle ne dérive pas dans le temps. "
                   "Les jours manquants du fichier ne sont pas comblés : le test suppose une série régulière.")

    st.markdown("#### 5. Comparaison avec la baseline de persistance (prévoir la valeur de la veille)")
    pdf = pd.concat([persistence_frame(g) for _, g in dc.groupby("city")]) if many else persistence_frame(dc)
    if len(pdf) < 10:
        st.warning("Pas assez de jours consécutifs pour calculer la baseline de persistance.")
    else:
        mae = lambda a: float(np.mean(np.abs(a - pdf.obs_tmax)))
        brier = lambda p: float(np.mean((p - pdf.wet) ** 2))
        t_vals = dict(model=mae(pdf.pred_tmax), raw=mae(pdf.raw_tmax), clim=mae(pdf.clim_tmax), pers=mae(pdf.p_tmax))
        b_vals = dict(model=brier(pdf.pred_p), raw=brier((pdf.raw_rain >= WET_MM).astype(float)),
                      clim=brier(pdf.clim_p), pers=brier(pdf.p_wet))
        order = [("model", "Modèle corrigé", ROYAL), ("raw", "Prévision brute", GREY),
                 ("clim", "Climatologie", LIGHT), ("pers", "Persistance (J-1)", RED)]
        fp_ = make_subplots(rows=1, cols=2, subplot_titles=("MAE température max (°C)", "Score de Brier (pluie)"))
        for col, vals in ((1, t_vals), (2, b_vals)):
            fp_.add_bar(x=[o[1] for o in order], y=[vals[o[0]] for o in order], marker_color=[o[2] for o in order],
                        text=[num(vals[o[0]], 3 if col == 2 else 2) for o in order], textposition="outside",
                        showlegend=False, row=1, col=col)
        fp_.update_yaxes(rangemode="tozero")
        show(style(fp_, f"Modèle vs persistance · {city} · {len(pdf)} jours-villes consécutifs", 420))

        def wil(a, b):
            try:
                return float(stats.wilcoxon(a, b).pvalue)
            except Exception:
                return np.nan
        e_mod, e_pers, e_raw = (pdf.pred_tmax - pdf.obs_tmax).abs(), (pdf.p_tmax - pdf.obs_tmax).abs(), (pdf.raw_tmax - pdf.obs_tmax).abs()
        comp = pd.DataFrame([
            ("Modèle vs persistance", pct(1 - t_vals["model"] / t_vals["pers"]) if t_vals["pers"] > 0 else "n/d",
             pct(1 - b_vals["model"] / b_vals["pers"]) if b_vals["pers"] > 0 else "n/d", num(wil(e_mod, e_pers), 4)),
            ("Modèle vs prévision brute", pct(1 - t_vals["model"] / t_vals["raw"]) if t_vals["raw"] > 0 else "n/d",
             pct(1 - b_vals["model"] / b_vals["raw"]) if b_vals["raw"] > 0 else "n/d", num(wil(e_mod, e_raw), 4)),
        ], columns=["Comparaison", "Gain MAE Tmax", "Gain Brier pluie", "p-value Wilcoxon (|erreur| Tmax)"])
        st.dataframe(comp, width="stretch", hide_index=True)
        beat = t_vals["model"] < t_vals["pers"] and b_vals["model"] < b_vals["pers"]
        st.markdown(f'<div class="note-card"><b>Lecture.</b> {"Le modèle bat la persistance sur la température et sur la pluie" if beat else "Le modèle ne bat pas la persistance sur les deux variables"} '
                    'pour cette ville. Une p-value de Wilcoxon inférieure à 0,05 indique que l\'écart d\'erreur absolue '
                    'est statistiquement significatif (test apparié, sans hypothèse de normalité).</div>', unsafe_allow_html=True)

with tab5:
    st.markdown(f"#### Données · {city}")
    counts = dc.city.value_counts().sort_index()
    st.caption(f"{len(dc):,} lignes · ".replace(",", " ") + " · ".join(f"{c} : {n}" for c, n in counts.items()))
    cols_show = [c for c in dc.columns if c not in ("wet", "res_raw")]
    st.dataframe(dc[cols_show], width="stretch", hide_index=True)
    st.download_button("Télécharger ces données (CSV)", dc[cols_show].to_csv(index=False).encode("utf-8"),
                       file_name="donnees_filtrees.csv", mime="text/csv")
