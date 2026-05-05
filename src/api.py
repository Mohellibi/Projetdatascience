"""
api.py — API REST FastAPI : Système de Maintenance Prédictive
-------------------------------------------------------------
Endpoints :
  GET  /health        → état du service
  POST /predict       → prédiction binaire panne / pas de panne
  GET  /model-info    → métadonnées du modèle chargé

Lancement :
  uvicorn src.api:app --reload --port 8000

Tests rapides :
  curl http://localhost:8000/health
  curl -X POST http://localhost:8000/predict \
       -H "Content-Type: application/json" \
       -d '{"vibration_rms":4.5,"temperature_motor":80,"rpm":3200,
            "pressure_level":5.5,"hours_since_maintenance":300,
            "ambient_temp":28,"current_phase_avg":18,
            "operating_mode":"peak","machine_type":"CNC"}'
  Swagger UI : http://localhost:8000/docs
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Constantes ─────────────────────────────────────────────────────────────
MODEL_PATH   = PROJECT_ROOT / "models" / "best_model.pkl"
RESULTS_PATH = PROJECT_ROOT / "models" / "eval_results.json"
VERSION      = "1.0.0"

# ── Chargement du modèle au démarrage ──────────────────────────────────────
_model              = None
_eval_results       = None
_model_name         = "unknown"
_model_metrics      = {}
_optimal_threshold  = 0.5

# ── Charge modèle au démarrage (une seule fois) ──────────────────────────────
# CHOIX : variables globales chargées au startup
# Justif : Chargement disque une seule fois (pas à chaque requête = performance++)
# Séquence : lecture MODEL_PATH → préprocesseur + modèle
#           lecture RESULTS_PATH → métriques, seuil optimal
def _load_artifacts() -> None:
    global _model, _eval_results, _model_name, _model_metrics, _optimal_threshold

    if os.path.exists(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)

    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r") as f:
            _eval_results = json.load(f)
        _model_name        = _eval_results.get("best_model", "unknown")
        _optimal_threshold = float(_eval_results.get("optimal_threshold", 0.5))
        test_r             = _eval_results.get("test_results", {})
        if _model_name in test_r:
            _model_metrics = test_r[_model_name]


_load_artifacts()

# ── Application FastAPI ────────────────────────────────────────────────────
app = FastAPI(
    title="API Maintenance Prédictive",
    description=(
        "Prédit la probabilité de panne d'une machine industrielle dans les 24 heures "
        "à partir des relevés de ses capteurs."
    ),
    version=VERSION,
)

# CHOIX : CORSMiddleware allow_all (développement)
# ⚠️ Production : restreindre allow_origins à domaines connus (sécurité XSS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],     # Dev: tous les domaines / Prod: ["https://dashboard.com"]
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Schémas Pydantic ───────────────────────────────────────────────────────

class SensorData(BaseModel):
    vibration_rms:           float = Field(..., ge=0,    le=20,   example=2.5,
                                           description="Vibration RMS (mm/s)")
    temperature_motor:       float = Field(..., ge=0,    le=200,  example=65.0,
                                           description="Température moteur (°C)")
    rpm:                     float = Field(..., ge=0,    le=6000, example=2900.0,
                                           description="Vitesse de rotation (RPM)")
    pressure_level:          float = Field(..., ge=0,    le=300,  example=4.5,
                                           description="Pression (bar)")
    hours_since_maintenance: float = Field(..., ge=0,    le=2000, example=300.0,
                                           description="Heures depuis la dernière maintenance")
    ambient_temp:            float = Field(..., ge=-20,  le=80,   example=25.0,
                                           description="Température ambiante (°C)")
    current_phase_avg:       float = Field(..., ge=0,    le=100,  example=15.0,
                                           description="Courant phase moyen (A)")
    operating_mode:          str   = Field(..., example="normal",
                                           description="Mode opératoire : idle | normal | peak")
    machine_type:            str   = Field(..., example="CNC",
                                           description="Type : CNC | Pump | Compressor | Robotic Arm")
    hour:                    Optional[int]   = Field(default=12, ge=0, le=23,
                                                     description="Heure de la journée (0-23)")
    day_of_week:             Optional[int]   = Field(default=1, ge=0, le=6,
                                                     description="Jour de la semaine (0=Lundi)")

    model_config = {"json_schema_extra": {"example": {
        "vibration_rms": 4.5, "temperature_motor": 80.0, "rpm": 3200.0,
        "pressure_level": 5.5, "hours_since_maintenance": 300.0,
        "ambient_temp": 28.0, "current_phase_avg": 18.0,
        "operating_mode": "peak", "machine_type": "CNC",
        "hour": 14, "day_of_week": 2,
    }}}


class PredictionResponse(BaseModel):
    prediction:  int   = Field(..., description="0 = normal, 1 = panne probable")
    probability: float = Field(..., description="Probabilité de panne (0.0 – 1.0)")
    risk_level:  str   = Field(..., description="FAIBLE | MODÉRÉ | ÉLEVÉ")
    recommendation: str
    model_used:  str
    timestamp:   str


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    model_name:   str
    version:      str
    timestamp:    str


class ModelInfoResponse(BaseModel):
    algorithm:    str
    version:      str
    features:     list[str]
    metrics:      dict
    thresholds:   dict


# ── Utilitaires ────────────────────────────────────────────────────────────

def _risk_level(prob: float) -> tuple[str, str]:
    if prob < 0.3:
        return "FAIBLE", "Aucune action immédiate requise. Poursuivez la surveillance de routine."
    elif prob < 0.6:
        return "MODÉRÉ", "Surveillance accrue recommandée. Augmentez la fréquence des relevés capteurs."
    else:
        return "ÉLEVÉ", "Intervention urgente recommandée. Planifiez une inspection dans les prochaines heures."


def _input_to_dataframe(data: SensorData) -> pd.DataFrame:
    return pd.DataFrame([{
        "vibration_rms":           data.vibration_rms,
        "temperature_motor":       data.temperature_motor,
        "current_phase_avg":       data.current_phase_avg,
        "pressure_level":          data.pressure_level,
        "rpm":                     data.rpm,
        "hours_since_maintenance": data.hours_since_maintenance,
        "ambient_temp":            data.ambient_temp,
        "hour":                    data.hour if data.hour is not None else 12,
        "day_of_week":             data.day_of_week if data.day_of_week is not None else 1,
        "operating_mode":          data.operating_mode,
        "machine_type":            data.machine_type,
    }])


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    """
    Santé du service : modèle chargé ?
    
    Retour :
    - status: "ok" (service prêt) ou "degraded" (chargement incomplet)
    - model_loaded: True si best_model.pkl existe et fitté
    
    USAGE : charge client appelle ça avant /predict
            (fail-fast si modèle absent)
    """
    """Vérifie l'état du service et la disponibilité du modèle."""
    return HealthResponse(
        status="ok" if _model is not None else "degraded",
        model_loaded=_model is not None,
        model_name=_model_name,
        version=VERSION,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
def predict(data: SensorData):
    """
    Prédit la probabilité de panne d'une machine dans les 24 heures.

    **Corps de la requête** : relevés des capteurs + contexte machine.

    **Réponse** :
    - `prediction` : 0 (normal) ou 1 (panne probable)
    - `probability` : probabilité entre 0 et 1
    - `risk_level` : FAIBLE / MODÉRÉ / ÉLEVÉ
    - `recommendation` : action recommandée au responsable maintenance
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non disponible. Lancez python main.py pour entraîner le modèle.",
        )

    # Validation du mode opératoire
    valid_modes = {"idle", "normal", "peak"}
    if data.operating_mode not in valid_modes:
        raise HTTPException(
            status_code=422,
            detail=f"operating_mode invalide : '{data.operating_mode}'. Valeurs acceptées : {sorted(valid_modes)}",
        )

    valid_types = {"CNC", "Pump", "Compressor", "Robotic Arm"}
    if data.machine_type not in valid_types:
        raise HTTPException(
            status_code=422,
            detail=f"machine_type invalide : '{data.machine_type}'. Valeurs acceptées : {sorted(valid_types)}",
        )

    df_input = _input_to_dataframe(data)
    prob     = float(_model.predict_proba(df_input)[0, 1])
    pred     = int(prob >= _optimal_threshold)
    risk, reco = _risk_level(prob)

    return PredictionResponse(
        prediction=pred,
        probability=round(prob, 4),
        risk_level=risk,
        recommendation=reco,
        model_used=_model_name,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Monitoring"])
def model_info():
    """Retourne les métadonnées et métriques du modèle actuellement déployé."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non disponible.",
        )

    from src.preprocessing import NUM_FEATURES, CAT_FEATURES
    features = NUM_FEATURES + CAT_FEATURES

    return ModelInfoResponse(
        algorithm=_model_name,
        version=VERSION,
        features=features,
        metrics={k: round(v, 4) for k, v in _model_metrics.items()},
        thresholds={
            "prediction_cutoff": round(_optimal_threshold, 4),
            "risk_faible_max":   0.3,
            "risk_modere_max":   0.6,
        },
    )


@app.post("/predict/batch", tags=["Prédiction"])
def predict_batch(records: list[SensorData]):
    """
    Prédit le risque pour plusieurs machines en une seule requête (max 100).

    Retourne une liste de prédictions dans le même ordre que l'entrée.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible.")

    if len(records) > 100:
        raise HTTPException(status_code=422, detail="Maximum 100 enregistrements par requête.")

    rows = [_input_to_dataframe(r).iloc[0].to_dict() for r in records]
    df_batch = pd.DataFrame(rows)
    probas   = _model.predict_proba(df_batch)[:, 1]

    results = []
    for i, prob in enumerate(probas):
        prob  = float(prob)
        pred  = int(prob >= _optimal_threshold)
        risk, reco = _risk_level(prob)
        results.append({
            "index":       i,
            "prediction":  pred,
            "probability": round(prob, 4),
            "risk_level":  risk,
            "recommendation": reco,
        })

    return {
        "count":     len(results),
        "results":   results,
        "model_used": _model_name,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


# ── Lancement direct ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
