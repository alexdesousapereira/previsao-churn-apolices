"""
Configurações centralizadas do modelo de previsão de churn.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = os.path.join(os.path.dirname(__file__), "dados")
OUTPUT_DIR = os.path.dirname(__file__)

# =============================================================================
# MODELO
# =============================================================================
RANDOM_STATE = 42
CV_FOLDS = 5

CHURN_THRESHOLD_ALTO  = 0.70
CHURN_THRESHOLD_MEDIO = 0.40

XGB_PARAMS = {
    "n_estimators":      300,
    "max_depth":         6,
    "learning_rate":     0.05,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "min_child_weight":  5,
    "gamma":             0.1,
    "eval_metric":       "logloss",
    "random_state":      RANDOM_STATE,
    "n_jobs":            -1,
}

# =============================================================================
# FEATURES
# =============================================================================
BASE_FEATURES = [
    # Contrato
    "vigencia_meses", "premio_mensal", "parcelas_pagas",
    "proporcao_paga", "meses_decorridos", "meses_ate_venc",
    "pct_receita_arrecadada",
    # Financeiro
    "taxa_receita", "desvio_premio_pct", "taxa_comissao_real",
    "comissao_percentual",
    # Produto
    "cobertura_ord", "premio_medio_mensal", "franquia_media",
    # Cliente
    "faixa_etaria_ord", "genero_bin", "pj_flag", "tempo_cliente_meses",
]

OHE_PREFIXES = ["forma_pagamento_", "ramo_", "tipo_", "regiao_"]

# =============================================================================
# BIGQUERY — camada silver
# =============================================================================
BQ_PROJECT_ID       = os.getenv("BQ_PROJECT_ID", "seguradora-xperiun")
BQ_DATASET          = os.getenv("BQ_DATASET",    "silver")
BQ_TABLE            = os.getenv("BQ_TABLE",       "previsao_churn")
BQ_LOCATION         = os.getenv("BQ_LOCATION",    "US")
BQ_CREDENTIALS_PATH = os.getenv("BQ_CREDENTIALS_PATH") or None
