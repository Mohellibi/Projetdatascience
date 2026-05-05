"""
src/models.py -- Definition et entrainement des 4 modeles
----------------------------------------------------------
Chaque modele est encapsule dans un Pipeline sklearn complet
(preprocesseur inclus) qui prend un DataFrame brut en entree.
Ce design permet de serialiser best_model.pkl en un seul objet
auto-suffisant, utilisable directement par app.py et api.py.

API publique :
  get_all_models(y_train)             -> dict {nom: Pipeline non fitte}
  run_cross_validation(models, ...)   -> DataFrame scores CV
  tune_xgboost(X_train, y_train)      -> Pipeline XGBoost optimise (RandomizedSearch)
  train_all_models(X_train, y_train)  -> (dict pipelines fittés, DataFrame CV)
  save_model(pipeline, path)          -> None
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, RandomizedSearchCV
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.preprocessing import build_pipeline

MODELS_DIR = "models"
SEED = 42


# ── Utilitaires internes ────────────────────────────────────────────────────

def _scale_pos_weight(y) -> float:
    """
    Calcule le ratio déséquilibre pour XGBoost.
    
    XGBoost n'a pas d'option class_weight comme sklearn,
    donc on utilise scale_pos_weight pour pénaliser les erreurs sur la classe minoritaire.
    Plus la panne est rare, plus ce ratio est élevé, plus on pénalise d'avoir loupé une panne.
    """
    return float((y == 0).sum() / (y == 1).sum())


def _make_pipeline(estimator) -> Pipeline:
    """Cree un Pipeline (preprocesseur frais + estimateur) pret a etre fitte."""
    return Pipeline([
        ("preprocessor", build_pipeline()),
        ("model", estimator),
    ])


# ── Definition des 4 modeles ────────────────────────────────────────────────

def get_all_models(y_train: pd.Series) -> dict:
    """
    Retourne les 4 modèles qu'on va entraîner.
    
    On teste plusieurs approches : une baseline linéaire pour comprendre,
    une forêt pour capturer les non-linéarités, un boosting pour la perf maximale,
    et un réseau de neurones (obligatoire pour le projet).
    
    Aucun n'est encore entraîné à ce stade - on les fitte après en cross-validation.
    """
    spw = _scale_pos_weight(y_train)

    models = {
        "LogReg": _make_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=SEED,
            )
        ),
        "RandomForest": _make_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                n_jobs=-1,
                random_state=SEED,
            )
        ),
        "XGBoost": _make_pipeline(
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                scale_pos_weight=spw,
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=SEED,
                verbosity=0,
            )
        ),
        "MLP": _make_pipeline(
            MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.1,
                random_state=SEED,
            )
        ),
    }
    return models


# ── Cross-validation ────────────────────────────────────────────────────────

def run_cross_validation(
    models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Évalue chaque modèle avec une validation croisée 5-folds.
    
    On découpe les données en 5 parties égales, puis on teste 5 fois :
    4 parties pour l'entraînement, 1 pour la validation. Ça donne une idée
    beaucoup plus robuste qu'un simple train/test split, surtout sur petit dataset.
    On regarde le F1-score surtout, mais aussi AUC, recall et precision.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scoring = {
        "f1"       : "f1",
        "roc_auc"  : "roc_auc",
        "recall"   : "recall",
        "precision": "precision",
    }

    rows = []
    for name, pipeline in models.items():
        if verbose:
            print(f"  CV [{name}]...", end=" ", flush=True)
        t0 = time.time()
        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=cv, scoring=scoring,
            n_jobs=-1, return_train_score=False,
        )
        elapsed = time.time() - t0

        rows.append({
            "Model"           : name,
            "CV_F1_mean"      : scores["test_f1"].mean(),
            "CV_F1_std"       : scores["test_f1"].std(),
            "CV_ROC_AUC_mean" : scores["test_roc_auc"].mean(),
            "CV_Recall_mean"  : scores["test_recall"].mean(),
            "CV_Precision_mean": scores["test_precision"].mean(),
            "CV_time_s"       : elapsed,
        })
        if verbose:
            print(f"F1={scores['test_f1'].mean():.3f} (+/-{scores['test_f1'].std():.3f})  "
                  f"AUC={scores['test_roc_auc'].mean():.3f}  "
                  f"({elapsed:.1f}s)")

    df = pd.DataFrame(rows).set_index("Model").round(4)
    return df


# ── Optimisation hyperparametres (XGBoost) ──────────────────────────────────

def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
    n_splits: int = 3,
    verbose: bool = True,
) -> Pipeline:
    """
    Optimise les hyperparamètres de XGBoost.
    
    XGBoost a beaucoup de paramètres possibles, impossible de tous les tester.
    On en tire 30 au hasard, on teste chacun en 3-fold cross-validation, et on
    garde le meilleur. C'est un bon compromis : assez rapide (90 fits),
    mais explore bien l'espace des paramètres.
    """
    spw = _scale_pos_weight(y_train)
    base_pipeline = _make_pipeline(
        XGBClassifier(
            scale_pos_weight=spw,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=SEED,
            verbosity=0,
        )
    )

    param_dist = {
        "model__n_estimators"    : [100, 200, 300, 400],
        "model__learning_rate"   : [0.03, 0.05, 0.1, 0.15, 0.2],
        "model__max_depth"       : [4, 5, 6, 7, 8],
        "model__subsample"       : [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__gamma"           : [0, 0.1, 0.2],
    }

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        base_pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        random_state=SEED,
        verbose=0,
    )

    if verbose:
        print(f"  RandomizedSearchCV XGBoost (n_iter={n_iter}, cv={n_splits})...")
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    best = search.best_estimator_
    if verbose:
        print(f"  Meilleur F1 CV : {search.best_score_:.4f}  ({elapsed:.1f}s)")
        print(f"  Meilleurs params : {search.best_params_}")

    return best


# ── Entrainement complet ─────────────────────────────────────────────────────

def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    run_tuning: bool = True,
    verbose: bool = True,
) -> tuple:
    """
    Entraîne les 4 modèles de façon méthodique.
    
    D'abord on évalue chacun avec cross-validation pour voir qui fait du bon travail.
    Si on demande le tuning, on fait aussi une recherche d'hyperparamètres pour XGBoost.
    Ensuite on réentraîne tous les modèles sur tout le dataset d'entraînement.
    On retourne les modèles entraînés et les scores de CV pour savoir lequel est meilleur.
    """
    if verbose:
        print("=" * 55)
        print("ETAPE 3 -- MODELISATION MULTI-ALGORITHMES")
        print("=" * 55)

    models = get_all_models(y_train)

    # -- Cross-validation
    if verbose:
        print("\n[1/3] Cross-validation 5-folds (StratifiedKFold) :")
    cv_results = run_cross_validation(models, X_train, y_train, verbose=verbose)

    # -- Tuning XGBoost
    if run_tuning:
        if verbose:
            print("\n[2/3] Optimisation hyperparametres (XGBoost) :")
        tuned_xgb = tune_xgboost(X_train, y_train, verbose=verbose)
        models["XGBoost_tuned"] = tuned_xgb

        # CV du modele tune pour inclure dans le tableau
        cv_tuned = run_cross_validation(
            {"XGBoost_tuned": tuned_xgb}, X_train, y_train, verbose=verbose
        )
        cv_results = pd.concat([cv_results, cv_tuned])

    # -- Fit final sur X_train complet
    if verbose:
        print("\n[3/3] Fit final sur X_train complet :")
    fitted_pipelines = {}
    for name, pipeline in models.items():
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        if verbose:
            print(f"  [OK] {name} fitte en {time.time()-t0:.1f}s")

    # -- Meilleur modele selon F1 CV
    best_name = cv_results["CV_F1_mean"].idxmax()

    if verbose:
        print(f"\n  Meilleur modele CV (F1) : {best_name}")
        print("\n--- Tableau comparatif (cross-validation) ---")
        print(cv_results[["CV_F1_mean", "CV_F1_std", "CV_ROC_AUC_mean",
                           "CV_Recall_mean"]].to_string())

    return fitted_pipelines, cv_results, best_name


# ── Serialisation ────────────────────────────────────────────────────────────

def save_model(pipeline: Pipeline, path: str = None) -> None:
    """Serialise un Pipeline complet (preprocesseur + modele) avec joblib."""
    if path is None:
        path = os.path.join(MODELS_DIR, "best_model.pkl")
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(pipeline, path)
    print(f"Modele sauvegarde -> {path}")


def load_model(path: str = None) -> Pipeline:
    if path is None:
        path = os.path.join(MODELS_DIR, "best_model.pkl")
    return joblib.load(path)


# ── Entree standalone ────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.preprocessing import load_data, get_features_and_target, split_data

    df = load_data()
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    fitted_pipelines, cv_results, best_name = train_all_models(
        X_train, y_train, run_tuning=True
    )

    best_pipeline = fitted_pipelines[best_name]
    save_model(best_pipeline)
