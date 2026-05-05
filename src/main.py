"""
main.py — Pipeline d'entraînement complet
-----------------------------------------
Exécute les étapes 2 à 5 du projet de bout en bout :
  1. Chargement & EDA rapide (stats + logs)
  2. Préprocessing (fit sur train uniquement)
  3. Entraînement des 4 modèles (+ tuning XGBoost)
  4 & 5. Évaluation + Interprétabilité (délégués à evaluation.run())
  6. Sauvegarde best_model.pkl + eval_results.json

Lancement : python main.py [--no-tuning] [--fast]
  --no-tuning  : désactive le RandomizedSearch (plus rapide, moins optimal)
  --fast       : désactive aussi SHAP (pour un test rapide du pipeline)
"""

import argparse
import time

# ── Arguments CLI ──────────────────────────────────────────────────────────
# CHOIX : flags de contrôle de rapidité
# --no-tuning  : skip RandomizedSearch XGBoost (économise 5-10min)
# --fast       : skip aussi SHAP (économise 2min) → mode test rapide (<2min total)
parser = argparse.ArgumentParser(description="Pipeline Maintenance Prédictive")
parser.add_argument("--no-tuning", action="store_true",
                    help="Désactiver le RandomizedSearch XGBoost")
parser.add_argument("--fast", action="store_true",
                    help="Mode rapide : pas de tuning, pas de SHAP")
args = parser.parse_args()

run_tuning = not (args.no_tuning or args.fast)
run_shap   = not args.fast

# ── Imports ────────────────────────────────────────────────────────────────
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.preprocessing import (
    load_data, get_features_and_target, split_data,
    build_pipeline, fit_and_save_preprocessor, validate_no_nan,
    get_feature_names, MODELS_DIR,
)
from src.models import train_all_models, save_model
from src.evaluation import run as eval_run

SEPARATOR = "=" * 60


def banner(title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Chargement & EDA rapide
# ══════════════════════════════════════════════════════════════════════════════
# But : charger données, vérifier qualité, afficher déséquilibre
# Chaque ÉTAPE séparée = structure claire, facile déboguer
banner("ÉTAPE 1 — Chargement des données & EDA rapide")
t_start = time.time()

df = load_data()
print(f"Dataset : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
print(f"Période : {df['timestamp'].min().date()}  →  {df['timestamp'].max().date()}")

X, y = get_features_and_target(df)
print(f"\nFeatures retenues : {X.shape[1]}")
print(f"Target 'failure_within_24h' :")
vc = y.value_counts()
print(f"  Sain  (0) : {vc[0]:>6,}  ({vc[0]/len(y):.1%})")
print(f"  Panne (1) : {vc[1]:>6,}  ({vc[1]/len(y):.1%})")
print(f"  Ratio déséquilibre : {vc[0]/vc[1]:.1f}:1")

print("\nStats descriptives (features numériques) :")
num_cols = X.select_dtypes("number").columns.tolist()
print(X[num_cols].describe().round(2).to_string())

nan_total = X.isnull().sum().sum()
print(f"\nValeurs manquantes : {nan_total} (sera imputé par le pipeline)")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Préprocessing
# ══════════════════════════════════════════════════════════════════════════════
# But : nettoyer, normaliser, split stratéfié
# Crité : fit preprocesseur SUR TRAIN uniquement (pas de data leakage)
banner("ÉTAPE 2 — Préprocessing")

X_train, X_test, y_train, y_test = split_data(X, y)
print(f"Split 80/20 stratifié → train : {len(X_train):,}  |  test : {len(X_test):,}")

preprocessor = build_pipeline()
fit_and_save_preprocessor(X_train, preprocessor)

X_train_t = preprocessor.transform(X_train)
X_test_t  = preprocessor.transform(X_test)

validate_no_nan(X_train_t, "X_train")
validate_no_nan(X_test_t,  "X_test")

feature_names = get_feature_names(preprocessor)
print(f"Features après OHE : {len(feature_names)}")


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Modélisation
# ══════════════════════════════════════════════════════════════════════════════# But : entraîner 4 modèles, comparer via cross-validation, tuner XGBoost
# Séquence :
#   1. CV sur hyperparams par défaut (base)    
#   2. RandomizedSearch XGBoost (si --no-tuning absent)
#   3. Fit final sur X_train complet pour chaque modèle
# Résultat : fitted_pipelines (4 ou 5 models), cv_results (scores CV)banner("ÉTAPE 3 — Modélisation multi-algorithmes")
print(f"Tuning XGBoost : {'activé' if run_tuning else 'désactivé (--no-tuning)'}")

fitted_pipelines, cv_results, best_cv_name = train_all_models(
    X_train, y_train,
    run_tuning=run_tuning,
    verbose=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPES 4 & 5 — Évaluation + Interprétabilité
# ══════════════════════════════════════════════════════════════════════════════
# But : Évaluer tous modèles sur test, sélectionner le meilleur, expliquer décisions
# ÉTAPE 4 : métriques test, courbes ROC, matrices confusion, false negatives, learning curves
# ÉTAPE 5 : permutation importance (tous), SHAP (meilleur seul)
# Délégué à evaluation.run() pour modularité
banner("ÉTAPES 4 & 5 — Évaluation et Interprétabilité")

comparison, best_name = eval_run(
    fitted_pipelines, cv_results,
    X_train, y_train, X_test, y_test,
    feature_names, best_cv_name,
    run_shap=run_shap,
)


# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 6 — Sauvegarde
# ══════════════════════════════════════════════════════════════════════════════
# But : sérialiser les artefacts prêts pour production
# Choix : stocker un pipeline complet avec le préprocesseur et le modèle.
#   Cela évite les erreurs si l'API et le dashboard n'utilisent pas le même traitement.
banner("ÉTAPE 6 — Sauvegarde des artefacts")

save_model(fitted_pipelines[best_name])

print(f"\nArtefacts sauvegardés :")
print(f"  models/best_model.pkl     → pipeline complet ({best_name})")
print(f"  models/preprocessor.pkl   → preprocesseur seul")
print(f"  models/eval_results.json  → métriques pour le dashboard")


# ══════════════════════════════════════════════════════════════════════════════
# RAPPORT FINAL
# ══════════════════════════════════════════════════════════════════════════════
# Affiche tableau comparatif complet + métriques meilleur modèle + instructions
# Pour lancer dashboard interactif : streamlit run app.py
banner("RAPPORT FINAL")

display_cols = [c for c in ["CV_F1_mean", "CV_F1_std", "F1", "ROC_AUC", "Recall", "PR_AUC"]
                if c in comparison.columns]
print(comparison[display_cols].round(4).to_string())

best_row = comparison.loc[best_name]
print(f"""
Modèle retenu : {best_name}
  F1       = {best_row.get('F1', 'N/A'):.4f}
  ROC-AUC  = {best_row.get('ROC_AUC', 'N/A'):.4f}
  Recall   = {best_row.get('Recall', 'N/A'):.4f}  → 🎨 Détection pannes (crité) 
  PR-AUC   = {best_row.get('PR_AUC', 'N/A'):.4f}

Durée totale : {time.time() - t_start:.1f}s
Figures      : reports/figures/
Dashboard    : streamlit run app.py
API          : uvicorn api:app --reload --port 8000
""")
