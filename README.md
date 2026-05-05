# Système Intelligent de Maintenance Prédictive Industrielle

**EFREI M2 — Data Engineering & AI | RNCP36739 Bloc 4**  
Projet Data Science — Maintenance prédictive multi-modèles

---

## Présentation

Ce projet conçoit un MVP complet de maintenance prédictive industrielle à partir de données capteurs (vibration, température, pression, RPM…).  
**Tâche principale** : prédiction binaire de panne dans les 24h (`failure_within_24h`).

Le système couvre l'ensemble du pipeline IA :
- Analyse exploratoire → Préprocessing → 4 modèles ML/DL → Évaluation → SHAP → Dashboard interactif → API REST


## Installation

```bash
pip install -r requirements.txt
```

---

## Utilisation

### Entraîner tous les modèles

```bash
python main.py
```

Produit `models/best_model.pkl` et `models/preprocessor.pkl`.

### Lancer le dashboard

```bash
streamlit run app.py
```

Le dashboard charge `models/best_model.pkl` — lancer `main.py` d'abord.

### Lancer l'API (optionnel)

```bash
uvicorn api:app --reload --port 8000
```

Swagger disponible sur `http://localhost:8000/docs`.

### Explorer l'EDA

```bash
jupyter notebook notebooks/01_EDA.ipynb
```

---

## Modèles implémentés

| # | Modèle | Rôle |
|---|---|---|
| M1 | Régression Logistique | Baseline interprétable |
| M2 | Random Forest | Non-linéarités, robuste aux outliers |
| M3 | XGBoost | Performance maximale (`scale_pos_weight`) |
| M4 | MLP (sklearn) | Deep Learning obligatoire |

Chaque modèle est encapsulé dans un `Pipeline(preprocesseur + modèle)` sklearn complet.

---

## Dataset

Source : [Kaggle — Industrial Machine Predictive Maintenance](https://www.kaggle.com/datasets/tatheerabbas/industrial-machine-predictive-maintenance)

| Variable | Rôle |
|---|---|
| `vibration_rms`, `temperature_motor`, `rpm`, `pressure_level`, `current_phase_avg` | Features capteurs |
| `operating_mode`, `machine_type` | Features catégorielles |
| `hours_since_maintenance`, `ambient_temp` | Features contextuelles |
| `failure_within_24h` | **Cible principale** (binaire) |
| `rul_hours`, `failure_type`, `estimated_repair_cost` | Exclues (data leakage) |

**Déséquilibre** : 85.2% sain / 14.8% panne → géré via `class_weight='balanced'` et `StratifiedKFold`.

---

## Résultats attendus

| Métrique | Minimum | Objectif |
|---|---|---|
| F1-Score | > 0.75 | > 0.85 |
| ROC-AUC | > 0.80 | > 0.90 |
| Recall | > 0.80 | > 0.90 |

---

## Auteurs

Projet réalisé dans le cadre du module Data Science M2 — EFREI Paris (2025-26).
