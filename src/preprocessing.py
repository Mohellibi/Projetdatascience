import pandas as pd
import numpy as np
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# ── Constantes ──────────────────────────────────────────────────────────────

DATA_PATH   = "data/predictive_maintenance_v3.csv"
MODELS_DIR  = "models"
TARGET      = "failure_within_24h"

# Colonnes à exclure : data leakage
# Attention - ces colonnes révèlent directement ce qui va se passer.
# Elles donneraient l'impression d'une performance parfaite, mais en production
# on n'aurait jamais accès à ces données 24h à l'avance.
LEAKAGE_COLS = ["rul_hours", "failure_type", "estimated_repair_cost"]

# Identifiants non prédictifs
ID_COLS = ["timestamp", "machine_id"]

# Features numériques après nettoyage
NUM_FEATURES = [
    "vibration_rms",
    "temperature_motor",
    "current_phase_avg",
    "pressure_level",
    "rpm",
    "hours_since_maintenance",
    "ambient_temp",
    "hour",           # extrait de timestamp
    "day_of_week",    # extrait de timestamp
]

# Features catégorielles
CAT_FEATURES = ["operating_mode", "machine_type"]


# ── Chargement & nettoyage initial ──────────────────────────────────────────

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Charge le CSV et extrait les features temporelles depuis timestamp."""
    df = pd.read_csv(path, parse_dates=["timestamp"])

    # Feature engineering temporel — signal faible mais non nul (cf. EDA section 7)
    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    return df


def get_features_and_target(df: pd.DataFrame, target: str = TARGET):
    """
    Sépare X et y en excluant les colonnes de leakage et les identifiants.
    Doit être appelé AVANT tout split ou fit.
    """
    drop_cols = LEAKAGE_COLS + ID_COLS + [target]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[target]
    return X, y


# ── Split stratifié ─────────────────────────────────────────────────────────

def split_data(X: pd.DataFrame, y: pd.Series,
               test_size: float = 0.2,
               random_state: int = 42):
    """
    Split 80/20 avec stratification pour préserver le ratio 85/15.
    Retourne X_train, X_test, y_train, y_test.
    
    On utilise la stratification pour s'assurer que le test set a la même distribution
    que le training set. Sans ça, on risque d'avoir un test avec 90% de cas sains,
    ce qui rendrait les métriques complètement trompeuses.
    Le random_state permet de reproduire exactement le même split à chaque run.
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


# ── Pipeline de preprocessing ────────────────────────────────────────────────

def build_pipeline(num_features: list = None,
                   cat_features: list = None) -> ColumnTransformer:
    """
    Construit et retourne un ColumnTransformer non fitté.

    Numériques : SimpleImputer(median) → StandardScaler
    Catégorielles : SimpleImputer(most_frequent) → OneHotEncoder

    Le StandardScaler est nécessaire pour LogisticRegression et MLP.
    Les modèles à base d'arbres (RF, XGBoost) ne le requièrent pas mais il
    ne leur nuit pas — un seul preprocesseur pour tous les modèles.
    """
    if num_features is None:
        num_features = NUM_FEATURES
    if cat_features is None:
        cat_features = CAT_FEATURES

    # Pour les colonnes numériques : d'abord on remplit les NaN, puis on normalise.
    # La médiane pour remplir, c'est plus robuste que la moyenne - les extrêmes ne
    # vont pas trop l'influencer. StandardScaler ramène tout entre -1 et 1,
    # ce que la régression logistique et les réseaux de neurones préfèrent.
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    # Pour les colonnes catégorielles : remplir les NaN avec la catégorie la plus courante,
    # puis transformer avec OneHotEncoder pour que les modèles comprennent.
    # Si on croise une catégorie inconnue en production, on la remplace par un vecteur de zéros.
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # On fabrique un seul preprocesseur qu'on va utiliser pour tous les modèles.
    # Ça garantit qu'on traite les données de la même façon partout.
    # Le preprocesseur et le modèle vont ensemble dans best_model.pkl, ce qui
    # rend l'API et le dashboard beaucoup plus simples à maintenir.
    # (Les arbres ne bénéficient pas du StandardScaler, mais ça ne les embête pas non plus)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_features),
            ("cat", categorical_transformer, cat_features),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer,
                      num_features: list = None,
                      cat_features: list = None) -> list:
    """Retourne les noms de features après transformation (utile pour SHAP)."""
    if num_features is None:
        num_features = NUM_FEATURES
    if cat_features is None:
        cat_features = CAT_FEATURES

    ohe = preprocessor.named_transformers_["cat"]["encoder"]
    cat_names = ohe.get_feature_names_out(cat_features).tolist()
    return num_features + cat_names


# ── Fit + sauvegarde ────────────────────────────────────────────────────────

def fit_and_save_preprocessor(X_train: pd.DataFrame,
                               preprocessor: ColumnTransformer,
                               path: str = None) -> ColumnTransformer:
    """
    On fitte le preprocesseur sur les données de train, puis on le sauvegarde.
    
    Très important : on fitte UNIQUEMENT sur le train. Si on le fittait sur train+test,
    on tricherait - on donnerait à notre test set une connaissance du futur.
    Le train set défini les paramètres (moyenne, écart-type, catégories). Ensuite on
    applique exactement les mêmes paramètres sur le test set et en production.
    """
    if path is None:
        path = os.path.join(MODELS_DIR, "preprocessor.pkl")

    os.makedirs(MODELS_DIR, exist_ok=True)
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, path)
    print(f"Preprocesseur sauvegarde -> {path}")
    return preprocessor


# ── Validation post-transform ────────────────────────────────────────────────

def validate_no_nan(X_transformed: np.ndarray, label: str = "set"):
    """Vérifie qu'il ne reste pas de NaN après transformation. Si y en a, ça va casser les modèles."""
    n_nan = np.isnan(X_transformed).sum()
    if n_nan > 0:
        raise ValueError(f"[preprocessing] {n_nan} NaN detectes dans {label} apres transform !")
    print(f"[OK] Aucun NaN dans {label} apres transformation ({X_transformed.shape})")


# ── Pipeline complet (utilisé par main.py) ──────────────────────────────────

def run(data_path: str = DATA_PATH, verbose: bool = True):
    """
    Exécute tout le processus de nettoyage et préparation des données.
    
    On charge le CSV, on retire les colonnes inutiles ou trompeuses, on découpe
    en train/test de façon équitable, puis on applique toutes les transformations
    (imputation, normalisation, encodage). Enfin on sauvegarde pour la suite.
    
    Retourne les données transformées et le preprocesseur pour plus tard.
    """
    if verbose:
        print("=" * 55)
        print("ETAPE 2 -- PREPARATION DES DONNEES")
        print("=" * 55)

    # 1. Chargement
    df = load_data(data_path)
    if verbose:
        print(f"Dataset charge : {df.shape[0]:,} lignes x {df.shape[1]} colonnes")

    # 2. X / y
    X, y = get_features_and_target(df)
    if verbose:
        print(f"Features retenues : {X.shape[1]}  |  Target : '{TARGET}'")
        print(f"Distribution cible -- sain: {(y==0).sum():,} ({(y==0).mean():.1%})  "
              f"panne: {(y==1).sum():,} ({(y==1).mean():.1%})")

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(X, y)
    if verbose:
        print(f"Train : {len(X_train):,}  |  Test : {len(X_test):,}  (stratified 80/20)")

    # 4. Build + fit
    preprocessor = build_pipeline()
    fit_and_save_preprocessor(X_train, preprocessor)

    # 5. Transform
    X_train_t = preprocessor.transform(X_train)
    X_test_t  = preprocessor.transform(X_test)

    # 6. Validation
    validate_no_nan(X_train_t, "X_train")
    validate_no_nan(X_test_t,  "X_test")

    # 7. Noms de features (pour SHAP)
    feature_names = get_feature_names(preprocessor)

    if verbose:
        print(f"Shape finale -- X_train: {X_train_t.shape}  |  X_test: {X_test_t.shape}")
        print(f"Features apres OHE : {len(feature_names)}")
        print("Preparation terminee.\n")

    return X_train_t, X_test_t, y_train, y_test, preprocessor, feature_names


# ── Entrée standalone ────────────────────────────────────────────────────────

if __name__ == "__main__":
    run()
