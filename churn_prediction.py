"""
Modelo de Previsão de Churn - Apólices de Seguro
=================================================
Prevê a probabilidade de churn para apólices ATIVAS no próximo mês.

Definição de Churn:
  - status = 'Cancelada'  → churn = 1
  - status = 'Vencida'    → churn = 0  (expirou naturalmente)
  - status = 'Ativa'      → alvo de previsão

Requisitos:
  pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn

Saída:
  previsao_churn.csv — todas as apólices ativas com probabilidade de churn
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
# 1. CONFIGURAÇÃO
# =============================================================================
BASE_DIR = os.path.join(os.path.dirname(__file__), "dados")
DATA_REFERENCIA = pd.Timestamp("today").normalize()  # data atual como referência

print("=" * 60)
print("  MODELO DE PREVISÃO DE CHURN - APÓLICES DE SEGURO")
print("=" * 60)
print(f"  Data de referência: {DATA_REFERENCIA.date()}")
print(f"  Diretório de dados: {BASE_DIR}\n")

# =============================================================================
# 2. CARGA DOS DADOS
# =============================================================================
print("[1/7] Carregando dados...")

f_apolice   = pd.read_csv(os.path.join(BASE_DIR, "f_apolice.csv"),
                          parse_dates=["data_inicio", "data_fim_prevista", "data_cancelamento"])
d_cliente   = pd.read_csv(os.path.join(BASE_DIR, "d_cliente.csv"))
d_produto   = pd.read_csv(os.path.join(BASE_DIR, "d_produto_seguradora.csv"))
d_canal     = pd.read_csv(os.path.join(BASE_DIR, "d_canal.csv"))
d_regiao    = pd.read_csv(os.path.join(BASE_DIR, "d_regiao.csv"))

print(f"  f_apolice  : {f_apolice.shape[0]:,} linhas")
print(f"  d_cliente  : {d_cliente.shape[0]:,} linhas")
print(f"  d_produto  : {d_produto.shape[0]:,} linhas")
print(f"  d_canal    : {d_canal.shape[0]:,} linhas")
print(f"  d_regiao   : {d_regiao.shape[0]:,} linhas\n")

print("  Distribuição de status:")
print(f_apolice["status"].value_counts().to_string())
print()

# =============================================================================
# 3. JOINS — MONTAR DATASET ÚNICO
# =============================================================================
print("[2/7] Realizando joins...")

df = (
    f_apolice
    # produto
    .merge(d_produto[["produto_id", "nome_produto", "ramo", "cobertura",
                       "premio_medio_mensal", "franquia_media"]],
           on="produto_id", how="left")
    # canal
    .merge(d_canal[["canal_id", "tipo", "comissao_percentual"]],
           on="canal_id", how="left")
    # cliente
    .merge(d_cliente[["cliente_id", "uf", "regiao_id", "faixa_etaria",
                       "genero", "tipo_cliente", "tempo_cliente_meses"]],
           on="cliente_id", how="left")
    # região
    .merge(d_regiao[["regiao_id", "regiao"]],
           on="regiao_id", how="left")
)

print(f"  Dataset unificado: {df.shape[0]:,} linhas x {df.shape[1]} colunas\n")

# =============================================================================
# 4. FEATURE ENGINEERING
# =============================================================================
print("[3/7] Engenharia de atributos...")

# --- 4.1 Target ---------------------------------------------------------------
# Churn = política Cancelada | Vencida/Ativa = não churn (para treinamento)
df["churn"] = (df["status"] == "Cancelada").astype(int)

# --- 4.2 Métricas financeiras -------------------------------------------------
df["taxa_receita"]        = df["receita_total"] / (df["receita_esperada"] + 1e-9)
df["desvio_premio"]       = df["premio_mensal"] - df["premio_medio_mensal"]
df["desvio_premio_pct"]   = df["desvio_premio"] / (df["premio_medio_mensal"] + 1e-9)
df["taxa_comissao_real"]  = df["comissao"] / (df["receita_total"] + 1e-9)

# --- 4.3 Ciclo do contrato ----------------------------------------------------
df["proporcao_paga"]      = df["parcelas_pagas"] / (df["vigencia_meses"] + 1e-9)
df["meses_decorridos"]    = (DATA_REFERENCIA - df["data_inicio"]).dt.days / 30.44
df["meses_ate_venc"]      = (df["data_fim_prevista"] - DATA_REFERENCIA).dt.days / 30.44
# Para apólices encerradas, dias até vencimento pode ser negativo — normalizar
df["meses_ate_venc"]      = df["meses_ate_venc"].clip(lower=-36)

# Se for cancelada, quantos meses após o início foi cancelada?
df["meses_ate_cancelamento"] = (
    (df["data_cancelamento"] - df["data_inicio"]).dt.days / 30.44
).fillna(0)

# Percentual de receita arrecadada vs esperada
df["pct_receita_arrecadada"] = (df["receita_total"] / (df["receita_esperada"] + 1e-9)).clip(0, 1)

# --- 4.4 Encoding de variáveis categóricas ------------------------------------
# Faixa etária — ordinal
faixa_map = {"18-25": 1, "26-35": 2, "36-45": 3, "46-55": 4, "56-65": 5, "65+": 6}
df["faixa_etaria_ord"] = df["faixa_etaria"].map(faixa_map).fillna(3)

# Cobertura — ordinal
cobertura_map = {"Básica": 1, "Completa": 2, "Premium": 3,
                 "Basica": 1}   # fallback encoding issues
df["cobertura_ord"] = df["cobertura"].map(cobertura_map).fillna(1)

# Gênero — binário
df["genero_bin"] = (df["genero"] == "Masculino").astype(int)

# Tipo cliente — binário
df["pj_flag"] = (df["tipo_cliente"] == "Pessoa Jurídica").astype(int)

# Salvar colunas de exibição antes do get_dummies (elas são removidas após a codificação)
DISPLAY_COLS = ["apolice_id", "forma_pagamento", "ramo", "cobertura", "regiao"]
df_display = df[DISPLAY_COLS].copy()

# One-hot encoding
df = pd.get_dummies(df, columns=["forma_pagamento", "ramo", "tipo", "regiao"],
                    drop_first=False, dtype=int)

print("  Features criadas com sucesso.\n")

# =============================================================================
# 5. PREPARAÇÃO DOS CONJUNTOS DE TREINO E PREVISÃO
# =============================================================================
print("[4/7] Separando treino e conjunto de previsão...")

# Features finais
FEATURES = [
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
    # One-hot dinâmicos (adicionados automaticamente)
]

# Adicionar colunas OHE criadas dinamicamente
# Filtra apenas colunas numéricas para evitar que colunas string com prefixo
# similar (ex: tipo_cliente) sejam incluídas por engano
ohe_cols = [c for c in df.columns if any(
    c.startswith(p) for p in ["forma_pagamento_", "ramo_", "tipo_", "regiao_"]
) and pd.api.types.is_numeric_dtype(df[c])]
FEATURES = FEATURES + ohe_cols

# Garantir que todas as features existem
FEATURES = [f for f in FEATURES if f in df.columns]

# Conjunto de TREINO: Vencidas + Canceladas
df_train = df[df["status"].isin(["Vencida", "Cancelada"])].copy()

# Conjunto de PREVISÃO: Ativas
df_pred  = df[df["status"] == "Ativa"].copy()

X_train = df_train[FEATURES].fillna(0)
y_train = df_train["churn"]

X_pred  = df_pred[FEATURES].fillna(0)

print(f"  Treino  — total: {len(df_train):,}  |  churn=1: {y_train.sum():,}  |  churn=0: {(~y_train.astype(bool)).sum():,}")
print(f"  Previsão— total: {len(df_pred):,} apólices ativas\n")

taxa_churn_treino = y_train.mean() * 100
print(f"  Taxa de churn no treino: {taxa_churn_treino:.1f}%")
if taxa_churn_treino < 35:
    print("  -> Desbalanceamento detectado. SMOTE sera aplicado.\n")

# =============================================================================
# 6. PRÉ-PROCESSAMENTO + BALANCEAMENTO + MODELO
# =============================================================================
print("[5/7] Treinando modelos...")

# --- 6.1 Pipeline com SMOTE + StandardScaler + XGBoost -----------------------
smote = SMOTE(random_state=42, k_neighbors=5)

scaler = StandardScaler()

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=0.1,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)

# Pipeline: SMOTE → Scaler → XGBoost
pipeline = ImbPipeline([
    ("smote",  smote),
    ("scaler", scaler),
    ("model",  xgb),
])

# --- 6.2 Validação cruzada estratificada (5 folds) ---------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("  Rodando validação cruzada (5-fold)...")
roc_scores = cross_val_score(pipeline, X_train, y_train, cv=cv,
                             scoring="roc_auc", n_jobs=-1)
pr_scores  = cross_val_score(pipeline, X_train, y_train, cv=cv,
                             scoring="average_precision", n_jobs=-1)

print(f"\n  ROC-AUC  (CV): {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
print(f"  PR-AUC   (CV): {pr_scores.mean():.4f} ± {pr_scores.std():.4f}\n")

# --- 6.3 Treino final no dataset completo ------------------------------------
print("  Treinando modelo final no dataset completo...")
pipeline.fit(X_train, y_train)
print("  Modelo treinado com sucesso!\n")

# --- 6.4 Avaliação no treino (sanity check) ----------------------------------
y_pred_train     = pipeline.predict(X_train)
y_proba_train    = pipeline.predict_proba(X_train)[:, 1]

print("  === Relatório de Classificação (dados de treino) ===")
print(classification_report(y_train, y_pred_train,
                             target_names=["Não Churn", "Churn"]))

# =============================================================================
# 7. IMPORTÂNCIA DAS FEATURES
# =============================================================================
print("[6/7] Gerando relatórios e gráficos...")

# Importância do modelo XGBoost (após pipeline)
feat_imp = pd.DataFrame({
    "feature":    FEATURES,
    "importance": pipeline.named_steps["model"].feature_importances_,
}).sort_values("importance", ascending=False).head(20)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Modelo de Previsão de Churn — Apólices de Seguro", fontsize=14, fontweight="bold")

# Importância das features
sns.barplot(data=feat_imp, y="feature", x="importance", ax=axes[0], palette="viridis")
axes[0].set_title("Top 20 Features por Importância")
axes[0].set_xlabel("Importância (Gain)")
axes[0].set_ylabel("")

# Distribuição de probabilidade de churn nas apólices ativas
y_proba_pred = pipeline.predict_proba(X_pred)[:, 1]
axes[1].hist(y_proba_pred, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
axes[1].set_title("Distribuição de Probabilidade de Churn\n(Apólices Ativas)")
axes[1].set_xlabel("Probabilidade de Churn")
axes[1].set_ylabel("Número de Apólices")
axes[1].axvline(x=0.5, color="red", linestyle="--", label="Limiar 50%")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), "churn_analise.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("  Gráfico salvo: churn_analise.png\n")

# =============================================================================
# 8. PREVISÃO NAS APÓLICES ATIVAS
# =============================================================================
print("[7/7] Gerando previsões para apólices ativas...")

df_resultado = df_pred[[
    "apolice_id", "cliente_id", "produto_id", "canal_id",
    "data_inicio", "data_fim_prevista", "vigencia_meses",
    "premio_mensal", "parcelas_pagas", "receita_total", "receita_esperada",
    "status",
    # Dimensões enriquecidas (ainda disponíveis após get_dummies)
    "nome_produto",
    "faixa_etaria", "genero", "tipo_cliente", "tempo_cliente_meses",
    "uf",
]].copy()

# Reincorporar colunas removidas pelo get_dummies a partir do backup
df_resultado = df_resultado.merge(df_display, on="apolice_id", how="left")

# Data de execução do modelo — permite comparar execuções futuras
DATA_EXECUCAO = pd.Timestamp.now().floor("s")  # timestamp completo (data + hora)
df_resultado["data_execucao"] = DATA_EXECUCAO

# Probabilidade de churn
df_resultado["prob_churn"]    = y_proba_pred
df_resultado["prob_nao_churn"] = 1 - y_proba_pred

# Classificação de risco
def classificar_risco(p):
    if p >= 0.70:
        return "ALTO"
    elif p >= 0.40:
        return "MÉDIO"
    else:
        return "BAIXO"

df_resultado["risco_churn"] = df_resultado["prob_churn"].apply(classificar_risco)

# Ordenar por maior probabilidade de churn
df_resultado = df_resultado.sort_values("prob_churn", ascending=False).reset_index(drop=True)
df_resultado.index += 1  # ranking começa em 1

# Salvar resultado — nome inclui data de execução para versionamento
output_filename = f"previsao_churn_{DATA_EXECUCAO.strftime('%Y%m%d_%H%M%S')}.csv"
output_path = os.path.join(os.path.dirname(__file__), output_filename)
df_resultado.to_csv(output_path, index_label="ranking", encoding="utf-8-sig")

# =============================================================================
# 9. RESUMO FINAL
# =============================================================================
print()
print("=" * 60)
print("  RESULTADO FINAL")
print("=" * 60)

total_ativas    = len(df_resultado)
alto_risco      = (df_resultado["risco_churn"] == "ALTO").sum()
medio_risco     = (df_resultado["risco_churn"] == "MÉDIO").sum()
baixo_risco     = (df_resultado["risco_churn"] == "BAIXO").sum()
prob_media      = df_resultado["prob_churn"].mean()

print(f"\n  Total de apólices ativas analisadas : {total_ativas:,}")
print(f"  Probabilidade média de churn        : {prob_media:.1%}")
print(f"\n  Segmentação por risco:")
print(f"    ALTO  (prob ≥ 70%): {alto_risco:,}  ({alto_risco/total_ativas:.1%})")
print(f"    MÉDIO (40–70%)    : {medio_risco:,}  ({medio_risco/total_ativas:.1%})")
print(f"    BAIXO (< 40%)     : {baixo_risco:,}  ({baixo_risco/total_ativas:.1%})")

print(f"\n  Top 10 apólices com maior risco de churn:")
print(df_resultado[["apolice_id", "cliente_id", "nome_produto", "ramo",
                     "prob_churn", "risco_churn"]].head(10).to_string(index=True))

print(f"\n  Arquivo gerado: {output_path}")
print(f"  Data de execução: {DATA_EXECUCAO}")
print("\n  Colunas do arquivo de saída:")
cols_desc = {
    "ranking"          : "Posição por risco (1 = maior prob.)",
    "data_execucao"    : "Timestamp da execução do modelo (para versionamento)",
    "apolice_id"       : "ID da apólice",
    "cliente_id"       : "ID do cliente",
    "nome_produto"     : "Nome do produto de seguro",
    "ramo"             : "Ramo (Automóvel / Vida / Residencial)",
    "cobertura"        : "Nível de cobertura",
    "faixa_etaria"     : "Faixa etária do cliente",
    "tipo_cliente"     : "PF ou PJ",
    "uf"               : "Estado",
    "regiao"           : "Região geográfica",
    "prob_churn"       : "Probabilidade de churn (0 a 1)",
    "prob_nao_churn"   : "Probabilidade de não churnar",
    "risco_churn"      : "Classificação de risco (ALTO/MÉDIO/BAIXO)",
}
for col, desc in cols_desc.items():
    print(f"    {col:<22}: {desc}")

print("\n  Modelo de validação cruzada (5-fold):")
print(f"    ROC-AUC : {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
print(f"    PR-AUC  : {pr_scores.mean():.4f} ± {pr_scores.std():.4f}")
print()
print("  Concluído com sucesso!")
print("=" * 60)
