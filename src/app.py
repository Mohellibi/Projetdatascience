"""
app.py — Dashboard Streamlit : Système de Maintenance Prédictive Industrielle
EFREI M2 Data Engineering & AI — Étape 6

Outil destiné au responsable maintenance :
  - Page 1 : Tableau de bord opérationnel (KPIs, tendances, alertes)
  - Page 2 : Simulation / Prédiction en temps réel
  - Page 3 : Explication d'une prédiction (SHAP + langage naturel)

Lancement : streamlit run src/app.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import joblib
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Configuration ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Maintenance Prédictive",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constantes ─────────────────────────────────────────────────────────────
DATA_PATH    = PROJECT_ROOT / "data" / "predictive_maintenance_v3.csv"
MODEL_PATH   = PROJECT_ROOT / "models" / "best_model.pkl"
RESULTS_PATH = PROJECT_ROOT / "models" / "eval_results.json"
API_URL      = "http://localhost:8000"

SENSOR_LABELS = {
    "vibration_rms":           "Vibration RMS (mm/s)",
    "temperature_motor":       "Température Moteur (°C)",
    "current_phase_avg":       "Courant Phase Moy. (A)",
    "pressure_level":          "Pression (bar)",
    "rpm":                     "Vitesse (RPM)",
    "hours_since_maintenance": "Heures depuis maintenance (h)",
    "ambient_temp":            "Température ambiante (°C)",
}

SENSOR_RANGES = {
    "vibration_rms":           (0.1,   10.0,  2.5,  0.1),
    "temperature_motor":       (28.0,  95.0,  51.0, 0.5),
    "current_phase_avg":       (2.0,   35.0,  8.8,  0.5),
    "pressure_level":          (10.0, 210.0,  59.0, 1.0),
    "rpm":                     (100,  4100,   1145, 50),
    "hours_since_maintenance": (0,     576,    173,  5),
    "ambient_temp":            (8.0,   18.0,  13.0, 0.5),
}

MODE_COLORS = {"idle": "#60A5FA", "normal": "#34D399", "peak": "#F87171"}

# ── Chargement (avec cache) ────────────────────────────────────────────────
# CHOIX CLÉS : Streamlit cache décorateurs
# @st.cache_data : cache résultats d'une fonction pure (données statiques)
#                 invalide si changement code/dépendances
# @st.cache_resource : cache objets chers (modèle ML, connexions DB)
#                      persiste même si code change
# TTL=30 : health check se réactualisent toutes les 30s

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    return df


@st.cache_resource
def load_model_for_shap():
    """Charge le modèle localement — utilisé uniquement pour le calcul SHAP (Page 3)."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data
def load_optimal_threshold() -> float:
    """Lit le seuil optimal calculé à l'entraînement depuis eval_results.json."""
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            data = __import__("json").load(f)
        return float(data.get("optimal_threshold", 0.5))
    return 0.5


@st.cache_data(ttl=30)
def check_api_health() -> dict:
    """Interroge GET /health et retourne le statut de l'API."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        if r.status_code == 200:
            return r.json()
    except requests.exceptions.ConnectionError:
        pass
    except Exception:
        pass
    return {"status": "unreachable", "model_loaded": False, "model_name": "—"}


# ── Sidebar ────────────────────────────────────────────────────────────────
# ARCHITECTURE : Navigation par radio buttons (exclusif)
# 3 pages distinctes pour 3 personas/use cases :
#   Page 1  : Manager santé opérationnel (KPIs, tendances, alertes)
#   Page 2  : Ingénieur maintenance (simulation "et si" en temps réel)
#   Page 3  : Technicien (explication IA locale : pourquoi cette alerte ?)
# Design : sidebar fixe + contenu dynamique = UX cohérente

with st.sidebar:
    st.title("⚙️ Maintenance Prédictive")
    st.caption("EFREI M2 — Projet Data Science")
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "🏭 Tableau de bord",
            "🔮 Simulation / Prédiction",
            "🔍 Comprendre une prédiction",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    health = check_api_health()
    api_ok    = health["status"] == "ok"
    model_ok  = health.get("model_loaded", False)
    st.markdown("**État du système**")
    st.markdown(f"{'✅' if api_ok else '🔴'} API : {'en ligne' if api_ok else health['status']}")
    st.markdown(f"{'✅' if model_ok else '⚠️'} Modèle : {health.get('model_name', '—') if model_ok else 'absent'}")
    if not api_ok:
        st.info("Lancez `uvicorn api:app --reload --port 8000`.")
    elif not model_ok:
        st.info("Lancez `python main.py` pour entraîner le modèle.")

    optimal_threshold = load_optimal_threshold()
    st.markdown(f"**Seuil décision** : `{optimal_threshold:.3f}`")


# ── Données ────────────────────────────────────────────────────────────────
df = load_data()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Tableau de bord opérationnel
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏭 Tableau de bord":
    st.title("🏭 Tableau de bord opérationnel")

    # ── Filtre par type de machine ─────────────────────────────────────────
    machine_types_all = sorted(df["machine_type"].unique().tolist())
    machine_filter = st.multiselect(
        "Filtrer par type de machine",
        options=machine_types_all,
        default=machine_types_all,
        help="Sélectionnez un ou plusieurs types pour filtrer l'ensemble du tableau de bord.",
    )
    if not machine_filter:
        st.warning("Sélectionnez au moins un type de machine.")
        st.stop()

    dff = df[df["machine_type"].isin(machine_filter)]

    # ── KPIs ──────────────────────────────────────────────────────────────
    n_machines  = dff["machine_id"].nunique()
    n_incidents = int(dff["failure_within_24h"].sum())
    panne_rate  = dff["failure_within_24h"].mean()

    vib_q95  = dff["vibration_rms"].quantile(0.95)
    temp_q95 = dff["temperature_motor"].quantile(0.95)
    n_alerte = int(((dff["vibration_rms"] > vib_q95) | (dff["temperature_motor"] > temp_q95)).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Machines surveillées",    f"{n_machines}")
    k2.metric("Incidents enregistrés",   f"{n_incidents:,}",
              delta=f"{panne_rate:.1%} du parc", delta_color="inverse")
    k3.metric("Observations hors-seuil", f"{n_alerte:,}",
              help="Vibration ou température dépassant le 95e percentile")
    k4.metric("Mode le plus risqué",
              dff.groupby("operating_mode")["failure_within_24h"].mean().idxmax().upper())

    st.divider()

    # ── Machines à surveiller en priorité ─────────────────────────────────
    st.subheader("Machines à surveiller en priorité")
    st.caption("Classées par taux de panne décroissant sur l'historique complet.")

    machines_stats = (
        dff.groupby(["machine_id", "machine_type"])
        .agg(
            Incidents=("failure_within_24h", "sum"),
            Observations=("failure_within_24h", "count"),
            Vibration_moy=("vibration_rms", "mean"),
            Temp_moy=("temperature_motor", "mean"),
            Heures_maint_moy=("hours_since_maintenance", "mean"),
        )
        .assign(Taux=lambda x: x["Incidents"] / x["Observations"])
        .reset_index()
        .sort_values("Taux", ascending=False)
        .head(15)
    )
    machines_stats["Taux (%)"] = (machines_stats["Taux"] * 100).round(1)

    display_machines = machines_stats[[
        "machine_id", "machine_type", "Incidents", "Taux (%)",
        "Vibration_moy", "Temp_moy", "Heures_maint_moy",
    ]].rename(columns={
        "machine_id":       "Machine",
        "machine_type":     "Type",
        "Vibration_moy":    "Vibration moy. (mm/s)",
        "Temp_moy":         "Temp. moy. (°C)",
        "Heures_maint_moy": "Heures maint. moy.",
    }).round(2)

    def _color_taux(val):
        if val >= 30:
            return "background-color: #FEE2E2; color: #DC2626; font-weight:600"
        elif val >= 15:
            return "background-color: #FEF3C7; color: #D97706"
        return ""

    st.dataframe(
        display_machines.style
        .applymap(_color_taux, subset=["Taux (%)"])
        .format({"Taux (%)": "{:.1f}%", "Vibration moy. (mm/s)": "{:.2f}",
                 "Temp. moy. (°C)": "{:.1f}", "Heures maint. moy.": "{:.0f}"}),
        use_container_width=True,
        height=340,
    )

    st.divider()

    # ── Tendance hebdomadaire des incidents ────────────────────────────────
    st.subheader("Évolution hebdomadaire des incidents")

    df_trend = (
        dff.set_index("timestamp")["failure_within_24h"]
        .resample("W").agg(["sum", "count"])
        .rename(columns={"sum": "Incidents", "count": "Observations"})
        .reset_index()
    )
    df_trend["Taux (%)"] = (df_trend["Incidents"] / df_trend["Observations"] * 100).round(2)

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Bar(
        x=df_trend["timestamp"], y=df_trend["Incidents"],
        name="Incidents / semaine", marker_color="#DC2626", opacity=0.75, yaxis="y1",
    ))
    fig_trend.add_trace(go.Scatter(
        x=df_trend["timestamp"], y=df_trend["Taux (%)"],
        name="Taux de panne (%)", mode="lines+markers",
        line=dict(color="#2563EB", width=2), yaxis="y2",
    ))
    fig_trend.update_layout(
        title="Incidents et taux de panne par semaine",
        xaxis_title="Semaine",
        yaxis=dict(title="Nombre d'incidents", side="left"),
        yaxis2=dict(title="Taux de panne (%)", side="right", overlaying="y", showgrid=False),
        legend=dict(x=0.01, y=0.99),
        height=360, margin=dict(t=45, b=30),
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    # ── Heatmap mode × type : taux de panne ───────────────────────────────
    st.subheader("Taux de panne : mode opératoire × type de machine")
    st.caption("Identifie les combinaisons les plus risquées pour planifier les fenêtres de maintenance.")

    heatmap_pivot = (
        dff.groupby(["machine_type", "operating_mode"])["failure_within_24h"]
        .mean()
        .unstack("operating_mode")
        .reindex(columns=["idle", "normal", "peak"])
    )
    fig_heat = px.imshow(
        heatmap_pivot * 100,
        text_auto=".1f",
        color_continuous_scale=[[0, "#DCFCE7"], [0.4, "#FEF3C7"], [1, "#DC2626"]],
        labels=dict(x="Mode opératoire", y="Type de machine", color="Taux (%)"),
        title="Taux de panne (%) par combinaison mode × type",
        aspect="auto",
    )
    fig_heat.update_traces(texttemplate="%{z:.1f}%")
    fig_heat.update_layout(height=300, margin=dict(t=50, b=20), coloraxis_showscale=False)
    st.plotly_chart(fig_heat, use_container_width=True)

    st.divider()

    # ── Répartition des incidents ──────────────────────────────────────────
    st.subheader("Incidents par type de machine et mode opératoire")

    col_left, col_right = st.columns(2)

    with col_left:
        mtype_df = (
            dff.groupby("machine_type")["failure_within_24h"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Incidents", "count": "Observations"})
            .assign(Taux=lambda x: x["Incidents"] / x["Observations"])
            .reset_index()
            .sort_values("Taux", ascending=True)
        )
        fig_mtype = px.bar(
            mtype_df, x="Taux", y="machine_type", orientation="h",
            color="Taux",
            color_continuous_scale=[[0, "#16A34A"], [0.5, "#D97706"], [1, "#DC2626"]],
            title="Taux de panne par type de machine",
            labels={"Taux": "Taux de panne", "machine_type": "Type"},
            text=mtype_df["Incidents"].astype(str) + " incidents",
        )
        fig_mtype.update_layout(height=310, margin=dict(t=45, b=20),
                                coloraxis_showscale=False, xaxis_tickformat=".0%")
        st.plotly_chart(fig_mtype, use_container_width=True)

    with col_right:
        mode_df = (
            dff.groupby("operating_mode")["failure_within_24h"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "Incidents", "count": "Observations"})
            .assign(Taux=lambda x: x["Incidents"] / x["Observations"])
            .reset_index()
        )
        fig_mode = px.bar(
            mode_df, x="operating_mode", y="Incidents",
            color="operating_mode", color_discrete_map=MODE_COLORS,
            title="Incidents par mode opératoire",
            labels={"operating_mode": "Mode", "Incidents": "Nombre d'incidents"},
            text="Incidents",
        )
        fig_mode.update_layout(height=310, margin=dict(t=45, b=20), showlegend=False)
        st.plotly_chart(fig_mode, use_container_width=True)

    # ── Capteurs déclencheurs ──────────────────────────────────────────────
    st.subheader("Écart des capteurs : panne vs fonctionnement normal")
    st.caption("Un écart positif élevé signale un capteur prédictif prioritaire.")

    num_sensors   = list(SENSOR_LABELS.keys())
    med_panne     = dff[dff["failure_within_24h"] == 1][num_sensors].median()
    med_sain      = dff[dff["failure_within_24h"] == 0][num_sensors].median()
    ecart_pct     = ((med_panne - med_sain) / med_sain.abs() * 100).round(1)

    ecart_df = pd.DataFrame({
        "Capteur":   [SENSOR_LABELS[k] for k in num_sensors],
        "Écart (%)": ecart_pct.values,
    }).sort_values("Écart (%)", ascending=True)

    fig_ecart = px.bar(
        ecart_df, x="Écart (%)", y="Capteur", orientation="h",
        color="Écart (%)",
        color_continuous_scale=[[0, "#6B7280"], [0.4, "#D97706"], [1, "#DC2626"]],
        title="Écart médian capteur : panne vs fonctionnement normal (%)",
        text_auto=".1f",
    )
    fig_ecart.update_layout(height=330, coloraxis_showscale=False, margin=dict(t=45, b=20))
    st.plotly_chart(fig_ecart, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Simulation / Prédiction en temps réel
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Simulation / Prédiction":
    st.title("🔮 Simulation / Prédiction en temps réel")

    _health = check_api_health()
    if _health["status"] == "unreachable":
        st.error("🔴 API non disponible. Lancez `uvicorn api:app --reload --port 8000`.")
        st.stop()
    if not _health.get("model_loaded", False):
        st.error("⚠️ Modèle non chargé par l'API. Lancez `python main.py`.")
        st.stop()

    st.info(
        "Saisissez les relevés actuels des capteurs de la machine à évaluer, "
        "puis cliquez sur **Estimer le risque**."
    )

    # ── Pré-remplissage par mode opératoire ───────────────────────────────
    _mode_medians = df.groupby("operating_mode")[list(SENSOR_LABELS.keys())].median()
    _KEYS = list(SENSOR_LABELS.keys())

    pf1, pf2 = st.columns([2, 1])
    with pf1:
        prefill_choice = st.selectbox(
            "Pré-remplir avec les valeurs médianes d'un mode",
            options=["— choisir —", "idle", "normal", "peak"],
            key="prefill_choice",
            help="Charge les valeurs typiques observées sur le parc pour ce mode opératoire.",
        )
    with pf2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Charger les valeurs", disabled=(prefill_choice == "— choisir —")):
            for k in _KEYS:
                lo, hi, _, step = SENSOR_RANGES[k]
                val = float(_mode_medians.loc[prefill_choice, k])
                val = max(lo, min(hi, round(val / step) * step))
                st.session_state[f"sl_{k}"] = val

    # ── Formulaire capteurs ────────────────────────────────────────────────
    col_params, col_result = st.columns([2, 1])

    with col_params:
        st.subheader("Relevés des capteurs")

        cc1, cc2 = st.columns(2)

        def _slider(sensor_key: str, col):
            lo, hi, default, step = SENSOR_RANGES[sensor_key]
            return col.slider(
                SENSOR_LABELS[sensor_key], lo, hi, default, step,
                key=f"sl_{sensor_key}",
            )

        vibration   = _slider("vibration_rms",           cc1)
        temp_motor  = _slider("temperature_motor",        cc1)
        rpm         = _slider("rpm",                      cc1)
        hours_maint = _slider("hours_since_maintenance",  cc1)

        current  = _slider("current_phase_avg", cc2)
        pressure = _slider("pressure_level",    cc2)
        ambient  = _slider("ambient_temp",      cc2)
        hour_day = cc2.slider("Heure de la journée", 0, 23, 12, key="sl_hour")

        st.markdown("**Contexte de la machine**")
        cx1, cx2, cx3 = st.columns(3)
        operating_mode = cx1.selectbox("Mode opératoire", ["idle", "normal", "peak"])
        machine_type   = cx2.selectbox("Type de machine",  ["CNC", "Pump", "Compressor", "Robotic Arm"])
        day_of_week    = cx3.slider("Jour (0 = Lun.)", 0, 6, 1, key="sl_dow")

        predict_btn = st.button(
            "🔮 Estimer le risque de panne", type="primary", use_container_width=True
        )

    # ── Résultat ───────────────────────────────────────────────────────────
    with col_result:
        st.subheader("Résultat")

        if predict_btn:
            payload = {
                "vibration_rms":           vibration,
                "temperature_motor":       temp_motor,
                "current_phase_avg":       current,
                "pressure_level":          pressure,
                "rpm":                     rpm,
                "hours_since_maintenance": hours_maint,
                "ambient_temp":            ambient,
                "hour":                    hour_day,
                "day_of_week":             day_of_week,
                "operating_mode":          operating_mode,
                "machine_type":            machine_type,
            }
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
                resp.raise_for_status()
                api_result = resp.json()
                prob = float(api_result["probability"])
                pred = int(api_result["prediction"])
                st.session_state["last_prediction"] = {
                    "prob": prob, "pred": pred, "input": payload,
                }
            except requests.exceptions.ConnectionError:
                st.error("🔴 Impossible de joindre l'API. Vérifiez que le serveur est lancé.")
            except requests.exceptions.HTTPError as e:
                st.error(f"Erreur API ({resp.status_code}) : {resp.json().get('detail', str(e))}")
            except Exception as e:
                st.error(f"Erreur inattendue : {e}")

        if "last_prediction" in st.session_state:
            result = st.session_state["last_prediction"]
            prob   = result["prob"]
            pred   = result["pred"]

            if prob < 0.3:
                risk_label, color, emoji = "FAIBLE",  "#16A34A", "🟢"
            elif prob < 0.6:
                risk_label, color, emoji = "MODÉRÉ",  "#D97706", "🟡"
            else:
                risk_label, color, emoji = "ÉLEVÉ",   "#DC2626", "🔴"

            st.markdown(
                f"""
                <div style="background:{color}18; border-left:4px solid {color};
                            padding:14px 18px; border-radius:6px; margin-bottom:12px;">
                    <div style="font-size:1em; color:{color}; font-weight:600; letter-spacing:.03em;">
                        {emoji} Risque {risk_label}
                    </div>
                    <div style="font-size:2.6em; font-weight:700; color:{color}; line-height:1.2;">
                        {prob:.1%}
                    </div>
                    <div style="color:#6b7280; font-size:0.85em; margin-top:4px;">
                        Probabilité de panne dans les 24h
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%", "font": {"size": 28}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar":  {"color": color, "thickness": 0.25},
                    "steps": [
                        {"range": [0,   30], "color": "#DCFCE7"},
                        {"range": [30,  60], "color": "#FEF3C7"},
                        {"range": [60, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.8, "value": round(optimal_threshold * 100, 1),
                    },
                },
                title={"text": "Niveau de risque", "font": {"size": 13}},
            ))
            fig_gauge.update_layout(height=230, margin=dict(t=40, b=5, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Recommandation d'action
            if pred == 1:
                st.error("⚠️ **Intervention recommandée** — planifiez une inspection dans les prochaines heures.")
            else:
                st.success("✅ **Fonctionnement normal** — aucune action immédiate requise.")
        else:
            st.markdown("*Renseignez les capteurs et cliquez sur* **Estimer le risque**.")

    # ── Comparaison avec le parc ───────────────────────────────────────────
    if "last_prediction" in st.session_state:
        st.divider()
        st.subheader("Position de la machine dans le parc")
        st.caption("Comparaison des relevés saisis par rapport aux valeurs médianes du parc.")

        rec      = st.session_state["last_prediction"]["input"]
        medians  = df[list(SENSOR_LABELS.keys())].median()
        pct_95   = df[list(SENSOR_LABELS.keys())].quantile(0.95)

        compare = pd.DataFrame({
            "Capteur":         [SENSOR_LABELS[k] for k in SENSOR_LABELS],
            "Valeur saisie":   [rec.get(k, np.nan) for k in SENSOR_LABELS],
            "Médiane parc":    [medians[k] for k in SENSOR_LABELS],
            "Seuil alerte":    [pct_95[k] for k in SENSOR_LABELS],
        })
        compare["Écart (%)"] = (
            (compare["Valeur saisie"] - compare["Médiane parc"]) / compare["Médiane parc"].abs() * 100
        ).round(1)
        compare["En alerte"] = compare["Valeur saisie"] > compare["Seuil alerte"]

        fig_comp = px.bar(
            compare, x="Capteur", y="Écart (%)",
            color="En alerte",
            color_discrete_map={True: "#DC2626", False: "#2563EB"},
            title="Écart par rapport à la médiane du parc (rouge = dépassement du seuil 95e percentile)",
            text_auto=".1f",
        )
        fig_comp.update_layout(
            height=350, showlegend=True, xaxis_tickangle=-25,
            legend=dict(title="Seuil dépassé", x=0.01, y=0.99),
        )
        st.plotly_chart(fig_comp, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Comprendre une prédiction
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Comprendre une prédiction":
    st.title("🔍 Comprendre une prédiction")
    st.caption(
        "Cette page explique **pourquoi** le modèle a émis une alerte pour une machine donnée. "
        "Elle est destinée à aider le responsable maintenance à prioriser ses interventions."
    )

    has_simulation = "last_prediction" in st.session_state
    model_for_shap = load_model_for_shap()
    has_model      = model_for_shap is not None

    if not has_model:
        st.error("⚠️ Modèle local introuvable. Lancez `python main.py`.")
        st.stop()

    if not has_simulation:
        st.warning(
            "💡 Aucune simulation en cours. "
            "Allez sur la page **Simulation / Prédiction**, saisissez les valeurs d'une machine "
            "et lancez une prédiction pour obtenir son explication ici."
        )
        st.stop()

    # ── Rappel de la prédiction ────────────────────────────────────────────
    result = st.session_state["last_prediction"]
    prob   = result["prob"]
    pred   = result["pred"]

    if prob < 0.3:
        color, emoji, risk_label = "#16A34A", "🟢", "FAIBLE"
    elif prob < 0.6:
        color, emoji, risk_label = "#D97706", "🟡", "MODÉRÉ"
    else:
        color, emoji, risk_label = "#DC2626", "🔴", "ÉLEVÉ"

    st.markdown(
        f"""
        <div style="background:{color}12; border:1px solid {color}50;
                    padding:12px 18px; border-radius:8px; margin-bottom:20px;">
            <b>Résultat de la dernière simulation :</b>
            {emoji} Risque <b>{risk_label}</b> — probabilité de panne = <b>{prob:.1%}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Calcul SHAP ───────────────────────────────────────────────────────
    if st.button("🔍 Analyser les facteurs déclencheurs", type="primary", use_container_width=True):
        with st.spinner("Analyse en cours…"):
            try:
                import shap
                from xgboost import XGBClassifier
                from sklearn.ensemble import RandomForestClassifier
                from sklearn.linear_model import LogisticRegression
                from src.preprocessing import get_feature_names

                rec       = result["input"]
                input_df  = pd.DataFrame([rec])
                preproc   = model_for_shap.named_steps["preprocessor"]
                clf       = model_for_shap.named_steps["model"]
                X_t       = preproc.transform(input_df)
                feat_names = get_feature_names(preproc)

                if isinstance(clf, (XGBClassifier, RandomForestClassifier)):
                    explainer = shap.TreeExplainer(clf)
                    sv = explainer.shap_values(X_t)
                    if isinstance(sv, list):
                        sv = sv[1]
                    base = (explainer.expected_value[1]
                            if hasattr(explainer.expected_value, "__len__")
                            else float(explainer.expected_value))
                elif isinstance(clf, LogisticRegression):
                    explainer = shap.LinearExplainer(clf, X_t)
                    sv        = explainer.shap_values(X_t)
                    base      = float(explainer.expected_value)
                else:
                    bg        = shap.sample(X_t, min(50, X_t.shape[0]))
                    explainer = shap.KernelExplainer(clf.predict_proba, bg)
                    sv_both   = explainer.shap_values(X_t[:1], nsamples=80)
                    sv        = sv_both[1] if isinstance(sv_both, list) else sv_both
                    base      = (explainer.expected_value[1]
                                 if hasattr(explainer.expected_value, "__len__")
                                 else float(explainer.expected_value))

                shap_df = (
                    pd.DataFrame({"feature": feat_names, "shap_value": sv[0]})
                    .assign(abs_val=lambda d: d["shap_value"].abs())
                    .sort_values("abs_val", ascending=False)
                    .head(10)
                    .drop(columns="abs_val")
                    .sort_values("shap_value")
                )
                shap_df["direction"] = shap_df["shap_value"].apply(
                    lambda v: "Augmente le risque" if v > 0 else "Réduit le risque"
                )

                st.session_state["shap_result"] = {
                    "shap_df": shap_df,
                }

            except Exception as exc:
                st.error(f"Erreur lors de l'analyse : {exc}")

    if "shap_result" in st.session_state:
        shap_df = st.session_state["shap_result"]["shap_df"]

        # ── Graphique orienté métier ───────────────────────────────────────
        st.subheader("Les 10 principaux facteurs de la prédiction")

        fig_shap = px.bar(
            shap_df, x="shap_value", y="feature", orientation="h",
            color="direction",
            color_discrete_map={
                "Augmente le risque": "#DC2626",
                "Réduit le risque":   "#16A34A",
            },
            title="Contribution de chaque facteur à la prédiction",
            labels={
                "shap_value": "Contribution au risque (→ positif = aggravant)",
                "feature":    "Facteur",
                "direction":  "Effet",
            },
            text_auto=".3f",
        )
        fig_shap.update_layout(
            height=420, margin=dict(t=50, b=20),
            legend=dict(x=0.01, y=0.01),
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        # ── Explication en langage naturel ────────────────────────────────
        st.subheader("Explication pour le responsable maintenance")

        top_pos = shap_df[shap_df["shap_value"] > 0].sort_values("shap_value", ascending=False).head(3)
        top_neg = shap_df[shap_df["shap_value"] < 0].sort_values("shap_value").head(3)

        col_exp1, col_exp2 = st.columns(2)
        with col_exp1:
            if not top_pos.empty:
                st.markdown("#### 🔺 Facteurs aggravants")
                for _, row_s in top_pos.iterrows():
                    raw_name = row_s["feature"]
                    label    = SENSOR_LABELS.get(raw_name, raw_name)
                    val      = result["input"].get(raw_name)
                    val_str  = f" (valeur : **{val}**)" if val is not None else ""
                    st.markdown(f"- **{label}**{val_str}")

        with col_exp2:
            if not top_neg.empty:
                st.markdown("#### 🔻 Facteurs favorables")
                for _, row_s in top_neg.iterrows():
                    raw_name = row_s["feature"]
                    label    = SENSOR_LABELS.get(raw_name, raw_name)
                    val      = result["input"].get(raw_name)
                    val_str  = f" (valeur : **{val}**)" if val is not None else ""
                    st.markdown(f"- **{label}**{val_str}")

        st.divider()
        st.subheader("Recommandation d'action")

        if prob >= 0.6:
            st.error(
                f"🚨 **Intervention urgente recommandée** ({prob:.1%} de risque). "
                f"Planifiez une inspection ou une maintenance dans les prochaines heures. "
                f"Surveillez particulièrement : "
                f"{', '.join(SENSOR_LABELS.get(r, r) for r in top_pos['feature'].tolist())}."
            )
        elif prob >= 0.3:
            st.warning(
                f"⚠️ **Surveillance accrue recommandée** ({prob:.1%} de risque). "
                f"Augmentez la fréquence des relevés. "
                f"Vérifiez : {', '.join(SENSOR_LABELS.get(r, r) for r in top_pos['feature'].tolist()[:2])}."
            )
        else:
            st.success(
                f"✅ **Aucune action immédiate requise** ({prob:.1%} de risque). "
                f"La machine fonctionne dans des paramètres normaux. "
                f"Poursuivez la surveillance de routine."
            )
