# Modelo de Previsão de Churn — Apólices de Seguro

Prevê a probabilidade de cancelamento (churn) de apólices **ativas** no próximo mês, utilizando XGBoost com balanceamento SMOTE e validação cruzada estratificada. O resultado é carregado diretamente na camada **silver** do BigQuery.

---

## Estrutura do projeto

```
modelo-previsao-churn/
├── main.py                        # Ponto de entrada
├── config.py                      # Configurações centralizadas
├── .env                           # Variáveis de ambiente (não versionar)
├── requirements.txt
├── dados/
│   ├── f_apolice.csv              # Fato: apólices (120 mil registros)
│   ├── d_cliente.csv              # Dimensão: clientes
│   ├── d_produto_seguradora.csv   # Dimensão: produtos
│   ├── d_canal.csv                # Dimensão: canais de venda
│   └── d_regiao.csv               # Dimensão: regiões
└── modules/
    ├── data_loader.py             # Carga e joins das tabelas
    ├── feature_engineering.py     # Engenharia de atributos
    ├── model_trainer.py           # Treino e validação cruzada
    ├── predictor.py               # Geração de previsões e ranking
    └── bigquery_uploader.py       # Carga na camada silver do BigQuery
```

---

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

---

## Configuração

Edite o arquivo `.env` na raiz do projeto:

```env
BQ_PROJECT_ID=seguradora-xperiun
BQ_DATASET=silver
BQ_TABLE=previsao_churn
BQ_LOCATION=US
BQ_CREDENTIALS_PATH=          # vazio = Application Default Credentials
```

### Autenticação

**Opção 1 — Application Default Credentials** (recomendado):
```bash
gcloud auth application-default login
```

**Opção 2 — Service Account Key File**:
```env
BQ_CREDENTIALS_PATH=caminho/para/service_account.json
```

---

## Como executar

```bash
python main.py
```

O modelo carrega os dados, treina, gera as previsões e envia tudo para `seguradora-xperiun.silver.previsao_churn`.

---

## Fluxo do modelo

```
Arquivos CSV (dados/)
        ↓
[data_loader]  →  Carga + joins das 5 tabelas
        ↓
[feature_engineering]  →  20+ features derivadas + encoding categórico
        ↓
[model_trainer]  →  Split treino (Vencida + Cancelada) / previsão (Ativa)
        ↓
Pipeline: SMOTE → StandardScaler → XGBoost
        ↓
Validação cruzada 5-fold  (ROC-AUC + PR-AUC)
        ↓
[predictor]  →  Probabilidade de churn + classificação de risco
        ↓
BigQuery  →  silver.previsao_churn
```

---

## Definição de churn

| Status da apólice | Papel no modelo |
|-------------------|-----------------|
| `Cancelada`       | churn = 1 (treino) |
| `Vencida`         | churn = 0 (treino) |
| `Ativa`           | alvo de previsão |

---

## Features utilizadas

| Grupo | Features |
|-------|----------|
| Contrato | vigencia_meses, parcelas_pagas, proporcao_paga, meses_decorridos, meses_ate_venc, pct_receita_arrecadada |
| Financeiro | taxa_receita, desvio_premio_pct, taxa_comissao_real, comissao_percentual, premio_mensal |
| Produto | cobertura_ord, premio_medio_mensal, franquia_media |
| Cliente | faixa_etaria_ord, genero_bin, pj_flag, tempo_cliente_meses |
| Categórico (OHE) | forma_pagamento, ramo, tipo de canal, regiao |

---

## Saída — BigQuery `silver.previsao_churn`

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `ranking` | INTEGER | Posição por risco (1 = maior probabilidade) |
| `data_execucao` | TIMESTAMP | Timestamp da execução |
| `apolice_id` | STRING | ID da apólice |
| `cliente_id` | STRING | ID do cliente |
| `nome_produto` | STRING | Nome do produto de seguro |
| `ramo` | STRING | Automóvel / Vida / Residencial / Saúde |
| `cobertura` | STRING | Nível de cobertura |
| `faixa_etaria` | STRING | Faixa etária do cliente |
| `tipo_cliente` | STRING | PF ou PJ |
| `uf` / `regiao` | STRING | Localização geográfica |
| `prob_churn` | FLOAT64 | Probabilidade de churn (0 a 1) |
| `prob_nao_churn` | FLOAT64 | Probabilidade de não churnar |
| `risco_churn` | STRING | ALTO / MÉDIO / BAIXO |

A tabela é **particionada por `data_execucao` (DAY)** e usa **`WRITE_APPEND`**, preservando o histórico completo de execuções.

### Classificação de risco

| Nível | Critério |
|-------|----------|
| ALTO  | prob_churn ≥ 70% |
| MÉDIO | 40% ≤ prob_churn < 70% |
| BAIXO | prob_churn < 40% |

---

## Permissões IAM necessárias

```
bigquery.datasets.get
bigquery.tables.create
bigquery.tables.updateData
bigquery.jobs.create
```

Role sugerida: **BigQuery Data Editor** + **BigQuery Job User**
