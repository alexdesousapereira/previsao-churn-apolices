"""
Carga e integração das tabelas de dados.
"""

import os
import pandas as pd


def load_data(base_dir: str) -> dict[str, pd.DataFrame]:
    """Carrega todos os arquivos CSV e retorna um dicionário de DataFrames."""
    tabelas = {
        "f_apolice": pd.read_csv(
            os.path.join(base_dir, "f_apolice.csv"),
            parse_dates=["data_inicio", "data_fim_prevista", "data_cancelamento"],
        ),
        "d_cliente":  pd.read_csv(os.path.join(base_dir, "d_cliente.csv")),
        "d_produto":  pd.read_csv(os.path.join(base_dir, "d_produto_seguradora.csv")),
        "d_canal":    pd.read_csv(os.path.join(base_dir, "d_canal.csv")),
        "d_regiao":   pd.read_csv(os.path.join(base_dir, "d_regiao.csv")),
    }

    print(f"  f_apolice  : {tabelas['f_apolice'].shape[0]:,} linhas")
    print(f"  d_cliente  : {tabelas['d_cliente'].shape[0]:,} linhas")
    print(f"  d_produto  : {tabelas['d_produto'].shape[0]:,} linhas")
    print(f"  d_canal    : {tabelas['d_canal'].shape[0]:,} linhas")
    print(f"  d_regiao   : {tabelas['d_regiao'].shape[0]:,} linhas")
    print()
    print("  Distribuição de status:")
    print(tabelas["f_apolice"]["status"].value_counts().to_string())
    print()

    return tabelas


def join_tables(tabelas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Une todas as dimensões na tabela fato e retorna o dataset unificado."""
    f_apolice = tabelas["f_apolice"]
    d_produto  = tabelas["d_produto"]
    d_canal    = tabelas["d_canal"]
    d_cliente  = tabelas["d_cliente"]
    d_regiao   = tabelas["d_regiao"]

    df = (
        f_apolice
        .merge(
            d_produto[["produto_id", "nome_produto", "ramo", "cobertura",
                        "premio_medio_mensal", "franquia_media"]],
            on="produto_id", how="left",
        )
        .merge(
            d_canal[["canal_id", "tipo", "comissao_percentual"]],
            on="canal_id", how="left",
        )
        .merge(
            d_cliente[["cliente_id", "uf", "regiao_id", "faixa_etaria",
                        "genero", "tipo_cliente", "tempo_cliente_meses"]],
            on="cliente_id", how="left",
        )
        .merge(
            d_regiao[["regiao_id", "regiao"]],
            on="regiao_id", how="left",
        )
    )

    print(f"  Dataset unificado: {df.shape[0]:,} linhas x {df.shape[1]} colunas")
    print()
    return df
