"""
Construção, validação cruzada e treino do modelo de churn.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from config import CV_FOLDS, RANDOM_STATE, XGB_PARAMS


def build_pipeline() -> ImbPipeline:
    """Constrói o pipeline SMOTE → StandardScaler → XGBoost."""
    smote  = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    scaler = StandardScaler()
    xgb    = XGBClassifier(**XGB_PARAMS)

    return ImbPipeline([
        ("smote",  smote),
        ("scaler", scaler),
        ("model",  xgb),
    ])


def cross_validate(
    pipeline: ImbPipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Executa validação cruzada estratificada (5-fold).

    Retorna:
        roc_scores - ROC-AUC por fold
        pr_scores  - PR-AUC por fold
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(f"  Rodando validação cruzada ({CV_FOLDS}-fold)...")
    roc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    pr_scores  = cross_val_score(pipeline, X, y, cv=cv, scoring="average_precision", n_jobs=-1)

    print(f"\n  ROC-AUC  (CV): {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
    print(f"  PR-AUC   (CV): {pr_scores.mean():.4f} ± {pr_scores.std():.4f}")
    print()

    return roc_scores, pr_scores


def train(pipeline: ImbPipeline, X: pd.DataFrame, y: pd.Series) -> ImbPipeline:
    """Treina o pipeline no dataset completo e retorna o modelo ajustado."""
    print("  Treinando modelo final no dataset completo...")
    pipeline.fit(X, y)
    print("  Modelo treinado com sucesso!")
    print()
    return pipeline


def prepare_splits(
    df: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Separa treino (Vencida + Cancelada) e previsão (Ativa).

    Retorna:
        X_train, y_train, X_pred, df_pred
    """
    df_train = df[df["status"].isin(["Vencida", "Cancelada"])].copy()
    df_pred  = df[df["status"] == "Ativa"].copy()

    X_train = df_train[features].fillna(0)
    y_train = df_train["churn"]
    X_pred  = df_pred[features].fillna(0)

    taxa_churn = y_train.mean() * 100
    print(f"  Treino  — total: {len(df_train):,}  |  churn=1: {y_train.sum():,}  |  churn=0: {(~y_train.astype(bool)).sum():,}")
    print(f"  Previsão— total: {len(df_pred):,} apólices ativas")
    print(f"  Taxa de churn no treino: {taxa_churn:.1f}%")
    if taxa_churn < 35:
        print("  -> Desbalanceamento detectado. SMOTE será aplicado.")
    print()

    return X_train, y_train, X_pred, df_pred
