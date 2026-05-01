"""
Modelo de Previsão de Churn — Apólices de Seguro
=================================================
Prevê a probabilidade de churn para apólices ATIVAS no próximo mês
e carrega o resultado diretamente na camada silver do BigQuery.

Definição de Churn:
  - status = 'Cancelada'  → churn = 1
  - status = 'Vencida'    → churn = 0  (expirou naturalmente)
  - status = 'Ativa'      → alvo de previsão

Uso:
  python main.py

Requisitos:
  pip install -r requirements.txt
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from config import BASE_DIR, RANDOM_STATE
from modules.bigquery_uploader import upload_to_bigquery
from modules.data_loader import load_data, join_tables
from modules.feature_engineering import build_features, get_feature_list
from modules.model_trainer import build_pipeline, cross_validate, prepare_splits, train
from modules.predictor import generate_predictions, print_summary

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


def main() -> None:
    data_referencia = pd.Timestamp("today").normalize()

    print("=" * 60)
    print("  MODELO DE PREVISÃO DE CHURN - APÓLICES DE SEGURO")
    print("=" * 60)
    print(f"  Data de referência : {data_referencia.date()}")
    print(f"  Diretório de dados : {BASE_DIR}")
    print()

    # ------------------------------------------------------------------
    # 1. Carga dos dados
    # ------------------------------------------------------------------
    print("[1/6] Carregando dados...")
    tabelas = load_data(BASE_DIR)

    # ------------------------------------------------------------------
    # 2. Joins
    # ------------------------------------------------------------------
    print("[2/6] Realizando joins...")
    df = join_tables(tabelas)

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    print("[3/6] Engenharia de atributos...")
    df, df_display = build_features(df, data_referencia)
    features       = get_feature_list(df)

    # ------------------------------------------------------------------
    # 4. Split treino / previsão
    # ------------------------------------------------------------------
    print("[4/6] Separando treino e conjunto de previsão...")
    X_train, y_train, X_pred, df_pred = prepare_splits(df, features)

    # ------------------------------------------------------------------
    # 5. Treino do modelo
    # ------------------------------------------------------------------
    print("[5/6] Treinando modelo...")
    pipeline              = build_pipeline()
    roc_scores, pr_scores = cross_validate(pipeline, X_train, y_train)
    pipeline              = train(pipeline, X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    print("  === Relatório de Classificação (dados de treino) ===")
    print(classification_report(y_train, y_pred_train, target_names=["Não Churn", "Churn"]))

    # ------------------------------------------------------------------
    # 6. Previsões + carga no BigQuery
    # ------------------------------------------------------------------
    print("[6/6] Gerando previsões para apólices ativas...")
    df_resultado = generate_predictions(pipeline, df_pred, X_pred, df_display)

    print("[BQ] Carregando previsões no BigQuery — camada silver...")
    upload_to_bigquery(df_resultado)

    # ------------------------------------------------------------------
    # Resumo final
    # ------------------------------------------------------------------
    print_summary(df_resultado, roc_scores, pr_scores)


if __name__ == "__main__":
    main()
