"""
Engenharia de atributos e codificação de variáveis categóricas.
"""

import pandas as pd
from config import BASE_FEATURES, OHE_PREFIXES


def build_features(df: pd.DataFrame, data_referencia: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cria todas as features derivadas e codifica variáveis categóricas.

    Retorna:
        df          - dataset completo com features
        df_display  - backup das colunas removidas pelo get_dummies
    """
    # Target
    df["churn"] = (df["status"] == "Cancelada").astype(int)

    # Métricas financeiras
    df["taxa_receita"]        = df["receita_total"] / (df["receita_esperada"] + 1e-9)
    df["desvio_premio"]       = df["premio_mensal"] - df["premio_medio_mensal"]
    df["desvio_premio_pct"]   = df["desvio_premio"] / (df["premio_medio_mensal"] + 1e-9)
    df["taxa_comissao_real"]  = df["comissao"] / (df["receita_total"] + 1e-9)

    # Ciclo do contrato
    df["proporcao_paga"]   = df["parcelas_pagas"] / (df["vigencia_meses"] + 1e-9)
    df["meses_decorridos"] = (data_referencia - df["data_inicio"]).dt.days / 30.44
    df["meses_ate_venc"]   = (df["data_fim_prevista"] - data_referencia).dt.days / 30.44
    df["meses_ate_venc"]   = df["meses_ate_venc"].clip(lower=-36)

    df["meses_ate_cancelamento"] = (
        (df["data_cancelamento"] - df["data_inicio"]).dt.days / 30.44
    ).fillna(0)

    df["pct_receita_arrecadada"] = (
        df["receita_total"] / (df["receita_esperada"] + 1e-9)
    ).clip(0, 1)

    # Encoding ordinal — faixa etária
    faixa_map = {"18-25": 1, "26-35": 2, "36-45": 3, "46-55": 4, "56-65": 5, "65+": 6}
    df["faixa_etaria_ord"] = df["faixa_etaria"].map(faixa_map).fillna(3)

    # Encoding ordinal — cobertura
    cobertura_map = {"Básica": 1, "Basica": 1, "Completa": 2, "Premium": 3}
    df["cobertura_ord"] = df["cobertura"].map(cobertura_map).fillna(1)

    # Encoding binário
    df["genero_bin"] = (df["genero"] == "Masculino").astype(int)
    df["pj_flag"]    = (df["tipo_cliente"] == "Pessoa Jurídica").astype(int)

    # Backup das colunas que serão removidas pelo get_dummies
    DISPLAY_COLS = ["apolice_id", "forma_pagamento", "ramo", "cobertura", "regiao"]
    df_display = df[DISPLAY_COLS].copy()

    # One-hot encoding
    df = pd.get_dummies(
        df,
        columns=["forma_pagamento", "ramo", "tipo", "regiao"],
        drop_first=False,
        dtype=int,
    )

    print("  Features criadas com sucesso.")
    print()
    return df, df_display


def get_feature_list(df: pd.DataFrame) -> list[str]:
    """Retorna a lista final de features incluindo colunas OHE geradas dinamicamente."""
    ohe_cols = [
        c for c in df.columns
        if any(c.startswith(p) for p in OHE_PREFIXES)
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    features = [f for f in BASE_FEATURES + ohe_cols if f in df.columns]
    return features
