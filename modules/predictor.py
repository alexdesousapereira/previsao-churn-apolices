"""
Geração de previsões, classificação de risco e exportação CSV.
"""

import os
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline

from config import CHURN_THRESHOLD_ALTO, CHURN_THRESHOLD_MEDIO, OUTPUT_DIR


def _classificar_risco(prob: float) -> str:
    if prob >= CHURN_THRESHOLD_ALTO:
        return "ALTO"
    elif prob >= CHURN_THRESHOLD_MEDIO:
        return "MÉDIO"
    return "BAIXO"


def generate_predictions(
    pipeline: ImbPipeline,
    df_pred: pd.DataFrame,
    X_pred: pd.DataFrame,
    df_display: pd.DataFrame,
) -> pd.DataFrame:
    """
    Gera probabilidades de churn para as apólices ativas e classifica o risco.

    Retorna DataFrame com ranking, probabilidades e classificação.
    """
    y_proba = pipeline.predict_proba(X_pred)[:, 1]

    df_resultado = df_pred[[
        "apolice_id", "cliente_id", "produto_id", "canal_id",
        "data_inicio", "data_fim_prevista", "vigencia_meses",
        "premio_mensal", "parcelas_pagas", "receita_total", "receita_esperada",
        "status", "nome_produto",
        "faixa_etaria", "genero", "tipo_cliente", "tempo_cliente_meses",
        "uf",
    ]].copy()

    # Reincorporar colunas removidas pelo get_dummies
    df_resultado = df_resultado.merge(df_display, on="apolice_id", how="left")

    df_resultado["data_execucao"]   = pd.Timestamp.now().floor("s")
    df_resultado["prob_churn"]      = y_proba
    df_resultado["prob_nao_churn"]  = 1 - y_proba
    df_resultado["risco_churn"]     = df_resultado["prob_churn"].apply(_classificar_risco)

    df_resultado = (
        df_resultado
        .sort_values("prob_churn", ascending=False)
        .reset_index(drop=True)
    )
    df_resultado.index += 1  # ranking começa em 1

    return df_resultado


def save_csv(df_resultado: pd.DataFrame) -> str:
    """Salva as previsões em CSV com timestamp no nome e retorna o caminho."""
    data_execucao = df_resultado["data_execucao"].iloc[0]
    filename      = f"previsao_churn_{data_execucao.strftime('%Y%m%d_%H%M%S')}.csv"
    output_path   = os.path.join(OUTPUT_DIR, filename)

    df_resultado.to_csv(output_path, index_label="ranking", encoding="utf-8-sig")
    print(f"  Arquivo salvo: {output_path}")
    return output_path


def print_summary(df_resultado: pd.DataFrame, roc_scores, pr_scores) -> None:
    """Exibe o resumo final no console."""
    total      = len(df_resultado)
    alto       = (df_resultado["risco_churn"] == "ALTO").sum()
    medio      = (df_resultado["risco_churn"] == "MÉDIO").sum()
    baixo      = (df_resultado["risco_churn"] == "BAIXO").sum()
    prob_media = df_resultado["prob_churn"].mean()

    print()
    print("=" * 60)
    print("  RESULTADO FINAL")
    print("=" * 60)
    print(f"\n  Total de apólices ativas analisadas : {total:,}")
    print(f"  Probabilidade média de churn        : {prob_media:.1%}")
    print(f"\n  Segmentação por risco:")
    print(f"    ALTO  (prob ≥ 70%): {alto:,}  ({alto/total:.1%})")
    print(f"    MÉDIO (40–70%)    : {medio:,}  ({medio/total:.1%})")
    print(f"    BAIXO (< 40%)     : {baixo:,}  ({baixo/total:.1%})")
    print(f"\n  Top 10 apólices com maior risco de churn:")
    print(
        df_resultado[["apolice_id", "cliente_id", "nome_produto", "ramo",
                      "prob_churn", "risco_churn"]]
        .head(10)
        .to_string(index=True)
    )
    print(f"\n  Modelo de validação cruzada (5-fold):")
    print(f"    ROC-AUC : {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
    print(f"    PR-AUC  : {pr_scores.mean():.4f} ± {pr_scores.std():.4f}")
    print()
    print("  Concluído com sucesso!")
    print("=" * 60)
