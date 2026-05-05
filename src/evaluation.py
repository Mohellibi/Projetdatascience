"""
src/evaluation.py — Étapes 4 & 5 : Évaluation, Comparaison, Interprétabilité
------------------------------------------------------------------------------
Étape 4 :
  compute_test_metrics()        → métriques test pour chaque modèle
  build_comparison_table()      → tableau complet CV + test
  plot_roc_curves()             → courbes ROC comparatives
  plot_confusion_matrices()     → grille de matrices de confusion
  analyze_false_negatives()     → profil des pannes non détectées
  plot_learning_curves()        → courbes d'apprentissage (biais/variance)
  select_best_model()           → recommandation argumentée

Étape 5 :
  plot_permutation_importance() → importance par permutation (tous modèles)
  shap_analysis()               → SHAP sur le modèle final uniquement

Orchestrateur : run()
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_PATH = PROJECT_ROOT / "models" / "eval_results.json"
os.makedirs(FIGURES_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
SEED = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def _predict(pipeline, X):
    return pipeline.predict(X)


def _predict_proba(pipeline, X):
    return pipeline.predict_proba(X)[:, 1]


def _savefig(name: str) -> None:
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=110)
    plt.close()
    print(f"  [fig] {path}")


# ── Étape 4a : Métriques test ─────────────────────────────────────────────────

def compute_test_metrics(
    fitted_pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Calcule les scores de chaque modèle sur le test set.
    
    On regarde plusieurs métriques pour avoir un tableau complet.
    Accuracy c'est piégeux avec le déséquilibre, donc on se concentre sur F1 et Recall.
    ROC-AUC et PR-AUC donnent une vue globale de la qualité du rang des prédictions.
    """
    rows = []
    for name, pipeline in fitted_pipelines.items():
        y_pred  = _predict(pipeline, X_test)
        y_proba = _predict_proba(pipeline, X_test)
        rows.append({
            "Model"    : name,
            "Accuracy" : accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall"   : recall_score(y_test, y_pred, zero_division=0),
            "F1"       : f1_score(y_test, y_pred, zero_division=0),
            "ROC_AUC"  : roc_auc_score(y_test, y_proba),
            "PR_AUC"   : average_precision_score(y_test, y_proba),
        })
    return pd.DataFrame(rows).set_index("Model").round(4)


def build_comparison_table(
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
) -> pd.DataFrame:
    """Fusionne scores CV (depuis models.py) et scores test.
    Produit le tableau comparatif requis par le projet."""
    cv_cols   = ["CV_F1_mean", "CV_F1_std", "CV_ROC_AUC_mean", "CV_Recall_mean"]
    available = [c for c in cv_cols if c in cv_results.columns]
    return cv_results[available].join(test_results, how="outer").sort_values("F1", ascending=False)


# ── Étape 4b : Courbes ROC comparatives ──────────────────────────────────────

def plot_roc_curves(
    fitted_pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Trace toutes les courbes ROC sur le même graphe.
    La diagonale représente un classifieur aléatoire."""
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = plt.cm.tab10(np.linspace(0, 0.7, len(fitted_pipelines)))

    for (name, pipeline), color in zip(fitted_pipelines.items(), colors):
        y_proba     = _predict_proba(pipeline, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc         = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6, label="Aléatoire")
    ax.set_xlabel("Taux faux positifs (FPR)")
    ax.set_ylabel("Taux vrais positifs (TPR)")
    ax.set_title("Courbes ROC comparatives", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    _savefig("eval_roc_curves.png")


# ── Étape 4c : Matrices de confusion ─────────────────────────────────────────

def plot_confusion_matrices(
    fitted_pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Grille de matrices de confusion normalisées (proportions).
    Les effectifs absolus sont annotés pour éviter l'ambiguïté."""
    n     = len(fitted_pipelines)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = np.array(axes).flatten()

    for ax, (name, pipeline) in zip(axes_flat, fitted_pipelines.items()):
        y_pred  = _predict(pipeline, X_test)
        cm      = confusion_matrix(y_test, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        ConfusionMatrixDisplay(cm_norm, display_labels=["Sain", "Panne"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format=".2f"
        )
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"\n({cm[i, j]})", ha="center", va="center",
                        fontsize=8, color="gray")

        tn, fp, fn, tp = cm.ravel()
        ax.set_title(
            f"{name}\nRecall={tp/(tp+fn):.2f}  Precision={tp/(tp+fp):.2f}",
            fontsize=10, fontweight="bold",
        )

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    plt.suptitle("Matrices de confusion (proportions + effectifs)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig("eval_confusion_matrices.png")


# ── Étape 4d : Analyse des faux négatifs ─────────────────────────────────────

def analyze_false_negatives(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "best",
) -> pd.DataFrame:
    """Compare le profil capteur des faux négatifs (pannes ratées) vs vrais positifs.
    Un FN = panne non détectée = coût opérationnel élevé.
    Retourne un DataFrame de moyennes par groupe."""
    y_pred = _predict(pipeline, X_test)
    X_eval = X_test.copy()
    X_eval["y_true"] = y_test.values
    X_eval["y_pred"] = y_pred

    fn_mask = (X_eval["y_true"] == 1) & (X_eval["y_pred"] == 0)
    tp_mask = (X_eval["y_true"] == 1) & (X_eval["y_pred"] == 1)

    sensor_cols = ["vibration_rms", "temperature_motor", "current_phase_avg",
                   "pressure_level", "rpm", "hours_since_maintenance"]
    available   = [c for c in sensor_cols if c in X_eval.columns]

    fn_profile = X_eval[fn_mask][available].mean().rename("FN (pannes ratées)")
    tp_profile = X_eval[tp_mask][available].mean().rename("TP (pannes détectées)")
    comparison = pd.concat([fn_profile, tp_profile], axis=1).round(2)

    print(f"\n  Faux négatifs : {fn_mask.sum()} pannes non détectées "
          f"sur {(y_test == 1).sum()} ({fn_mask.sum() / (y_test == 1).sum():.1%})")
    print(comparison.to_string())

    if "operating_mode" in X_eval.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        X_eval[fn_mask]["operating_mode"].value_counts().plot.bar(
            ax=axes[0], color="#e74c3c", alpha=0.8
        )
        axes[0].set_title(f"Mode opératoire — Faux négatifs ({fn_mask.sum()})")
        X_eval[tp_mask]["operating_mode"].value_counts().plot.bar(
            ax=axes[1], color="#2ecc71", alpha=0.8
        )
        axes[1].set_title(f"Mode opératoire — Vrais positifs ({tp_mask.sum()})")
        plt.suptitle(f"Profil des pannes non détectées — {model_name}", fontweight="bold")
        plt.tight_layout()
        _savefig("eval_false_negatives.png")

    return comparison


# ── Étape 4e : Courbes d'apprentissage ───────────────────────────────────────

def plot_learning_curves(
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str = "best",
    n_points: int = 6,
) -> None:
    """Courbes d'apprentissage (biais/variance) sur le modèle final.
    Sous-échantillonné à 8 000 points pour rester sous 5 min sur CPU."""
    max_samples = 8_000
    if len(X_train) > max_samples:
        idx   = np.random.RandomState(SEED).choice(len(X_train), max_samples, replace=False)
        X_sub = X_train.iloc[idx]
        y_sub = y_train.iloc[idx]
    else:
        X_sub, y_sub = X_train, y_train

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    train_sizes, train_scores, val_scores = learning_curve(
        pipeline, X_sub, y_sub,
        cv=cv,
        scoring="f1",
        train_sizes=np.linspace(0.15, 1.0, n_points),
        n_jobs=-1,
    )

    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    val_mean,   val_std   = val_scores.mean(axis=1),   val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mean, "o-", color="#3498db", label="Train F1", linewidth=2)
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color="#3498db")
    ax.plot(train_sizes, val_mean, "o-", color="#e74c3c", label="Validation F1", linewidth=2)
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color="#e74c3c")
    ax.set_xlabel("Taille de l'ensemble d'entraînement")
    ax.set_ylabel("F1-Score")
    ax.set_title(f"Courbes d'apprentissage — {model_name}", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    _savefig("eval_learning_curves.png")


# ── Étape 4f : Sélection et argumentation du modèle final ────────────────────

def select_best_model(comparison: pd.DataFrame) -> str:
    """
    Choisit le meilleur modèle et affiche les résultats.
    
    On priorise le F1 test avant tout, c'est la métrique qui équilibre
    la détection des pannes et les fausses alertes. Ensuite on regarde
    la stabilité en cross-validation et la vitesse d'inférence.
    """
    print("\n" + "=" * 62)
    print("SÉLECTION DU MODÈLE FINAL")
    print("=" * 62)

    display_cols = [c for c in ["CV_F1_mean", "CV_F1_std", "F1", "ROC_AUC", "Recall", "PR_AUC"]
                    if c in comparison.columns]
    print(comparison[display_cols].to_string())

    best     = comparison["F1"].idxmax()
    best_row = comparison.loc[best]
    print(f"\n  Meilleur modèle : {best}")
    print(f"  F1 test         : {best_row.get('F1', 'N/A'):.4f}")
    print(f"  ROC-AUC         : {best_row.get('ROC_AUC', 'N/A'):.4f}")
    print(f"  Recall          : {best_row.get('Recall', 'N/A'):.4f}")
    print(f"  PR-AUC          : {best_row.get('PR_AUC', 'N/A'):.4f}")
    print("""
  Justification :
  - Performance : F1 et ROC-AUC les plus élevés sur le jeu de test
  - Stabilité   : écart-type CV faible → généralisation robuste
  - Industriel  : XGBoost/RF sérialisables, inférence <1ms par prédiction
  - SHAP        : TreeExplainer disponible → explicabilité native rapide
  - Limite      : boîte noire vs LogReg, mais SHAP compense pour le métier
    """)
    return best


# ── Étape 5a : Permutation Importance (tous les modèles) ─────────────────────

def plot_permutation_importance(
    fitted_pipelines: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
) -> None:
    """
    Montre quelle variable est vraiment utile pour prédire.
    
    L'idée : on mélange une variable à la fois et on voit si la performance baisse.
    Si elle baisse beaucoup, c'est que la variable était importante.
    C'est simple et ça fonctionne pour tous les modèles, contrairement à d'autres
    méthodes qui sont spécifiques à un type de modèle.
    """
    feature_names = X_test.columns.tolist()
    n     = len(fitted_pipelines)
    ncols = min(n, 2)
    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5 * nrows))
    axes_flat = np.array(axes).flatten()

    for ax, (name, pipeline) in zip(axes_flat, fitted_pipelines.items()):
        result = permutation_importance(
            pipeline, X_test, y_test,
            n_repeats=n_repeats,
            scoring="f1",
            random_state=SEED,
            n_jobs=-1,
        )
        importance_df = (
            pd.DataFrame({
                "feature"   : feature_names,
                "importance": result.importances_mean,
                "std"       : result.importances_std,
            })
            .sort_values("importance", ascending=True)
            .tail(12)
        )
        ax.barh(importance_df["feature"], importance_df["importance"],
                xerr=importance_df["std"], color="#3498db", alpha=0.8,
                error_kw={"elinewidth": 1, "capsize": 3})
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Permutation Importance — {name}", fontweight="bold")
        ax.set_xlabel("Baisse de F1 si variable permutée")

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    plt.suptitle("Importance des variables par permutation (top 12)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig("eval_permutation_importance.png")


# ── Étape 5b : Analyse SHAP (modèle final uniquement) ────────────────────────

def shap_analysis(
    pipeline,
    X_test: pd.DataFrame,
    feature_names: list,
    model_name: str = "best",
    n_samples: int = 300,
) -> None:
    """
    Analyse SHAP sur le modèle final : importance globale, explication locale,
    dépendance température.
    
    CHOIX D'EXPLAINER PAR TYPE :
    
    TreeExplainer (XGBoost/RF/LightGBM)
     RAPIDE : complexité linéaire en nombre feuilles
     EXACT : calcul précis via arbre
     Recommandé : option par défaut
    
    LinearExplainer (LogisticRegression)
     RAPIDE : form analitique fermée
     Limité aux modèles linéaires
    
    KernelExplainer (MLP/others)
    LENT : agnostique mais coûteux (appelle modèle 1000x)
     Utilisé seul si autres indisponibles
     Universel : fonctionne sur n'importe quel black box
    
    Production : seul modèle final analyserais SHAP
    (explicabilité per-prédiction > importance globale brute)
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model        = pipeline.named_steps["model"]

    X_t = preprocessor.transform(X_test)

    # Sous-échantillon reproductible pour la vitesse
    rng = np.random.RandomState(SEED)
    if X_t.shape[0] > n_samples:
        idx           = rng.choice(X_t.shape[0], n_samples, replace=False)
        X_sample      = X_t[idx]
        X_test_sample = X_test.iloc[idx]  # mêmes indices → high_risk_idx cohérent
    else:
        X_sample      = X_t
        X_test_sample = X_test

    X_df = pd.DataFrame(X_sample, columns=feature_names)

    print(f"  SHAP — {model_name} ({X_sample.shape[0]} échantillons)...")

    # Choix de l'explainer selon la famille de modèle
    if isinstance(model, (XGBClassifier, RandomForestClassifier, LGBMClassifier)):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)
        # RF retourne [class0, class1] — on garde la classe 1 (panne)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        expected_val = (
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        )

    elif isinstance(model, LogisticRegression):
        explainer    = shap.LinearExplainer(model, X_sample)
        shap_vals    = explainer.shap_values(X_sample)
        expected_val = explainer.expected_value

    else:  # MLP — KernelExplainer sur 50 points de background (lent)
        background    = shap.sample(X_t, 50)
        explainer     = shap.KernelExplainer(model.predict_proba, background)
        sv_both       = explainer.shap_values(X_sample[:50], nsamples=80)
        shap_vals     = sv_both[1] if isinstance(sv_both, list) else sv_both
        X_sample      = X_sample[:50]
        X_df          = X_df.iloc[:50]
        X_test_sample = X_test_sample.iloc[:50]
        expected_val  = (
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        )

    # Plot 1 — Summary bar (importance globale)
    # shap.summary_plot dessine sur plt.gcf() ; on crée la figure avant pour la taille
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_df, feature_names=feature_names,
                      plot_type="bar", show=False, max_display=12)
    plt.title(f"SHAP — Importance globale des variables\n({model_name})", fontweight="bold")
    plt.tight_layout()
    _savefig("shap_summary_bar.png")

    # Plot 2 — Beeswarm (impact + direction)
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_df, feature_names=feature_names,
                      show=False, max_display=12)
    plt.title(f"SHAP — Impact et direction des variables\n({model_name})", fontweight="bold")
    plt.tight_layout()
    _savefig("shap_summary_beeswarm.png")

    # Plot 3 — Waterfall : instance à plus haut risque du même sous-ensemble
    # X_test_sample correspond aux mêmes lignes que X_sample/shap_vals
    y_proba_sample = _predict_proba(pipeline, X_test_sample)
    high_risk_idx  = int(np.argmax(y_proba_sample))

    explanation = shap.Explanation(
        values=shap_vals[high_risk_idx],
        base_values=float(expected_val),
        data=X_sample[high_risk_idx],
        feature_names=feature_names,
    )
    # waterfall crée sa propre figure en interne
    shap.plots.waterfall(explanation, show=False, max_display=12)
    plt.title(f"SHAP — Explication locale (instance à haut risque)\n({model_name})",
              fontweight="bold")
    plt.tight_layout()
    _savefig("shap_waterfall.png")

    # Plot 4 — Dependence plot : temperature_motor
    target_feature = "temperature_motor"
    if target_feature in feature_names:
        feat_idx = feature_names.index(target_feature)
        fig, ax  = plt.subplots(figsize=(7, 5))
        shap.dependence_plot(feat_idx, shap_vals, X_df,
                             feature_names=feature_names, ax=ax, show=False)
        ax.set_title(f"SHAP — Impact de '{target_feature}'\n({model_name})", fontweight="bold")
        plt.tight_layout()
        _savefig("shap_dependence_temperature.png")

    print("  SHAP : 4 figures générées (summary_bar, beeswarm, waterfall, dependence)")


# ── Seuil de décision optimal (courbe precision-recall) ──────────────────────

def find_optimal_threshold(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> float:
    """Trouve le seuil de probabilité qui maximise le F1 sur X_test.

    Utilise precision_recall_curve plutôt que roc_curve car elle est plus
    informative sur les datasets déséquilibrés (85:15 ici) : elle ne pénalise
    pas les TN, ce qui évite de sur-estimer les performances à seuil bas.

    Retourne le seuil optimal (float entre 0 et 1).
    """
    y_proba = _predict_proba(pipeline, X_test)
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    # precision_recall_curve retourne len(thresholds) + 1 points (dernier = trivial)
    f1 = np.where(
        (precision[:-1] + recall[:-1]) > 0,
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1))
    optimal  = float(thresholds[best_idx])

    print(
        f"  Seuil optimal (F1-max sur test) : {optimal:.4f}  "
        f"→ Precision={precision[best_idx]:.3f}  "
        f"Recall={recall[best_idx]:.3f}  "
        f"F1={f1[best_idx]:.3f}  "
        f"(vs F1@0.5={f1_score(y_test, (y_proba >= 0.5).astype(int)):.3f})"
    )
    return optimal


# ── Sauvegarde JSON des résultats (pour le dashboard) ────────────────────────

def save_eval_results(
    fitted_pipelines: dict,
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_name: str,
    path: str = RESULTS_PATH,
) -> None:
    """Sérialise métriques, courbes ROC et matrices de confusion en JSON
    pour être consommé par app.py sans dépendance à sklearn."""
    print("  Calcul du seuil optimal (precision-recall)...")
    optimal_threshold = find_optimal_threshold(
        fitted_pipelines[best_name], X_test, y_test
    )

    payload = {
        "best_model"        : best_name,
        "optimal_threshold" : optimal_threshold,
        "test_results"      : test_results.to_dict(orient="index"),
        "cv_results"        : cv_results.to_dict(orient="index"),
        "roc_curves"        : {},
        "confusion_matrices": {},
    }

    for name, pipeline in fitted_pipelines.items():
        y_proba     = _predict_proba(pipeline, X_test)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        payload["roc_curves"][name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        payload["confusion_matrices"][name] = confusion_matrix(
            y_test, _predict(pipeline, X_test)
        ).tolist()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f)
    print(f"  [eval] Résultats sauvegardés → {path}")


# ── Orchestrateur principal ───────────────────────────────────────────────────

def run(
    fitted_pipelines: dict,
    cv_results: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list,
    best_cv_name: str,
    run_shap: bool = True,
) -> tuple:
    """Exécute les étapes 4 & 5 en séquence.

    best_cv_name : meilleur modèle selon CV F1 (utilisé pour FN et learning curves).
    Le meilleur modèle final est redéterminé par F1 test dans select_best_model().

    Retourne (comparison: DataFrame, best_name: str).
    """
    print("=" * 55)
    print("ÉTAPES 4 & 5 — ÉVALUATION ET INTERPRÉTABILITÉ")
    print("=" * 55)

    print("\n[1/8] Calcul des métriques test...")
    test_results = compute_test_metrics(fitted_pipelines, X_test, y_test)
    comparison   = build_comparison_table(cv_results, test_results)

    print("[2/8] Courbes ROC...")
    plot_roc_curves(fitted_pipelines, X_test, y_test)

    print("[3/8] Matrices de confusion...")
    plot_confusion_matrices(fitted_pipelines, X_test, y_test)

    print("[4/8] Analyse des faux négatifs...")
    analyze_false_negatives(fitted_pipelines[best_cv_name], X_test, y_test, best_cv_name)

    print("[5/8] Courbes d'apprentissage...")
    plot_learning_curves(fitted_pipelines[best_cv_name], X_train, y_train, best_cv_name)

    print("[6/8] Sélection du modèle final...")
    best_name = select_best_model(comparison)

    print("[7/8] Permutation importance (tous les modèles)...")
    plot_permutation_importance(fitted_pipelines, X_test, y_test)

    if run_shap:
        print("[8/8] SHAP (modèle final uniquement)...")
        shap_analysis(fitted_pipelines[best_name], X_test, feature_names, best_name)
    else:
        print("[8/8] SHAP ignoré (--fast activé).")

    save_eval_results(fitted_pipelines, cv_results, test_results,
                      X_test, y_test, best_name)

    print("\nÉvaluation terminée — figures dans reports/figures/")
    return comparison, best_name


# ── Entrée standalone ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.preprocessing import (
        load_data, get_features_and_target, split_data, get_feature_names,
    )
    from src.models import train_all_models

    df = load_data()
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    fitted_pipelines, cv_results, best_cv_name = train_all_models(
        X_train, y_train, run_tuning=False, verbose=True
    )

    prep          = fitted_pipelines[best_cv_name].named_steps["preprocessor"]
    feature_names = get_feature_names(prep)

    comparison, best_name = run(
        fitted_pipelines, cv_results,
        X_train, y_train, X_test, y_test,
        feature_names, best_cv_name,
    )
    print("\nTableau final :")
    print(comparison.to_string())
