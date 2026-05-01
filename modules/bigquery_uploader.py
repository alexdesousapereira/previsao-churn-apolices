"""
Carga das previsões de churn na camada silver do BigQuery.

Tabela de destino: <project>.<dataset>.previsao_churn
Estratégia de escrita: WRITE_APPEND — cada execução acrescenta novos registros,
    permitindo histórico de previsões ao longo do tempo.

Pré-requisitos:
    pip install google-cloud-bigquery google-cloud-bigquery-storage pyarrow db-dtypes

Autenticação:
    Opção 1 — Application Default Credentials (recomendado em Cloud / Workload Identity):
        Deixe BQ_CREDENTIALS_PATH = None em config.py e execute:
            gcloud auth application-default login

    Opção 2 — Service Account Key File:
        Defina BQ_CREDENTIALS_PATH com o caminho para o arquivo JSON em config.py.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from google.cloud import bigquery
from google.cloud.bigquery import SchemaField, WriteDisposition, TimePartitioning, TimePartitioningType
from google.oauth2 import service_account

from config import BQ_CREDENTIALS_PATH, BQ_DATASET, BQ_LOCATION, BQ_PROJECT_ID, BQ_TABLE

logger = logging.getLogger(__name__)

# Esquema explícito da tabela silver.previsao_churn
_SCHEMA = [
    SchemaField("ranking",              "INTEGER",   mode="NULLABLE"),
    SchemaField("data_execucao",        "TIMESTAMP", mode="REQUIRED"),
    SchemaField("apolice_id",           "STRING",    mode="REQUIRED"),
    SchemaField("cliente_id",           "STRING",    mode="NULLABLE"),
    SchemaField("produto_id",           "STRING",    mode="NULLABLE"),
    SchemaField("canal_id",             "STRING",    mode="NULLABLE"),
    SchemaField("data_inicio",          "DATE",      mode="NULLABLE"),
    SchemaField("data_fim_prevista",    "DATE",      mode="NULLABLE"),
    SchemaField("vigencia_meses",       "INTEGER",   mode="NULLABLE"),
    SchemaField("premio_mensal",        "FLOAT64",   mode="NULLABLE"),
    SchemaField("parcelas_pagas",       "INTEGER",   mode="NULLABLE"),
    SchemaField("receita_total",        "FLOAT64",   mode="NULLABLE"),
    SchemaField("receita_esperada",     "FLOAT64",   mode="NULLABLE"),
    SchemaField("status",               "STRING",    mode="NULLABLE"),
    SchemaField("nome_produto",         "STRING",    mode="NULLABLE"),
    SchemaField("forma_pagamento",      "STRING",    mode="NULLABLE"),
    SchemaField("ramo",                 "STRING",    mode="NULLABLE"),
    SchemaField("cobertura",            "STRING",    mode="NULLABLE"),
    SchemaField("faixa_etaria",         "STRING",    mode="NULLABLE"),
    SchemaField("genero",               "STRING",    mode="NULLABLE"),
    SchemaField("tipo_cliente",         "STRING",    mode="NULLABLE"),
    SchemaField("tempo_cliente_meses",  "INTEGER",   mode="NULLABLE"),
    SchemaField("uf",                   "STRING",    mode="NULLABLE"),
    SchemaField("regiao",               "STRING",    mode="NULLABLE"),
    SchemaField("prob_churn",           "FLOAT64",   mode="REQUIRED"),
    SchemaField("prob_nao_churn",       "FLOAT64",   mode="REQUIRED"),
    SchemaField("risco_churn",          "STRING",    mode="REQUIRED"),
]

# Colunas esperadas na ordem do esquema (exceto ranking, que vem do index)
_COLUNAS_SAIDA = [f.name for f in _SCHEMA if f.name != "ranking"]


def _get_client(
    project_id: str,
    credentials_path: Optional[str],
) -> bigquery.Client:
    if credentials_path:
        credentials = service_account.Credentials.from_service_account_file(
            credentials_path,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        return bigquery.Client(project=project_id, credentials=credentials)
    return bigquery.Client(project=project_id)


def _preparar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona e formata as colunas para compatibilidade com o esquema BQ."""
    df = df.copy()

    # ranking é o índice
    df["ranking"] = df.index

    # Converter datas para date (BigQuery DATE)
    for col in ("data_inicio", "data_fim_prevista"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col]).dt.date

    # Garantir tipos numéricos corretos
    int_cols   = ["vigencia_meses", "parcelas_pagas", "tempo_cliente_meses", "ranking"]
    float_cols = ["premio_mensal", "receita_total", "receita_esperada", "prob_churn", "prob_nao_churn"]

    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Selecionar apenas as colunas do esquema na ordem correta
    colunas = ["ranking"] + _COLUNAS_SAIDA
    colunas_existentes = [c for c in colunas if c in df.columns]
    return df[colunas_existentes]


def upload_to_bigquery(
    df: pd.DataFrame,
    project_id: str = BQ_PROJECT_ID,
    dataset: str = BQ_DATASET,
    table: str = BQ_TABLE,
    credentials_path: Optional[str] = BQ_CREDENTIALS_PATH,
    location: str = BQ_LOCATION,
) -> None:
    """
    Carrega o DataFrame de previsões de churn na camada silver do BigQuery.

    A tabela é particionada por data_execucao (DAY) e criada automaticamente
    na primeira execução. Execuções subsequentes acrescentam novos registros
    (WRITE_APPEND), preservando o histórico completo de previsões.

    Args:
        df              - DataFrame com as previsões geradas por generate_predictions()
        project_id      - ID do projeto GCP
        dataset         - Dataset BigQuery (ex: "silver")
        table           - Nome da tabela (ex: "previsao_churn")
        credentials_path- Caminho para o JSON da service account (None = ADC)
        location        - Localização do dataset BQ (ex: "US", "southamerica-east1")
    """
    table_ref = f"{project_id}.{dataset}.{table}"
    print(f"  Conectando ao BigQuery: {table_ref}")

    client  = _get_client(project_id, credentials_path)
    df_bq   = _preparar_dataframe(df)
    n_linhas = len(df_bq)

    job_config = bigquery.LoadJobConfig(
        schema=_SCHEMA,
        write_disposition=WriteDisposition.WRITE_APPEND,
        time_partitioning=TimePartitioning(
            type_=TimePartitioningType.DAY,
            field="data_execucao",
        ),
        source_format=bigquery.SourceFormat.PARQUET,
    )

    print(f"  Enviando {n_linhas:,} registros para o BigQuery...")
    job = client.load_table_from_dataframe(df_bq, table_ref, job_config=job_config)
    job.result()  # aguarda conclusão

    if job.errors:
        raise RuntimeError(f"Erros no job BigQuery: {job.errors}")

    tabela_bq = client.get_table(table_ref)
    print(f"  Carga concluída. Tabela {table_ref} agora possui {tabela_bq.num_rows:,} linhas no total.")
    print()
