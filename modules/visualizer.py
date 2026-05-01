"""
Geração de gráficos de análise do modelo.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.pipeline import Pipeline as ImbPipeline

from config import OUTPUT_DIR


def plot_analysis(
    pipeline: ImbPipeline,
    features: list[str],
    y_proba_pred: np.ndarray,
) -> None:
    """Gera e salva gráfico com importância de features e distribuição de probabilidades."""
    feat_imp = (
        pd.DataFrame({
            "feature":    features,
            "importance": pipeline.named_steps["model"].feature_importances_,
        })
        .sort_values("importance", ascending=False)
        .head(20)
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Modelo de Previsão de Churn — Apólices de Seguro",
        fontsize=14,
        fontweight="bold",
    )

    sns.barplot(data=feat_imp, y="feature", x="importance", ax=axes[0], palette="viridis")
    axes[0].set_title("Top 20 Features por Importância")
    axes[0].set_xlabel("Importância (Gain)")
    axes[0].set_ylabel("")

    axes[1].hist(y_proba_pred, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    axes[1].set_title("Distribuição de Probabilidade de Churn\n(Apólices Ativas)")
    axes[1].set_xlabel("Probabilidade de Churn")
    axes[1].set_ylabel("Número de Apólices")
    axes[1].axvline(x=0.5, color="red", linestyle="--", label="Limiar 50%")
    axes[1].legend()

    plt.tight_layout()
    output_path = os.path.join(OUTPUT_DIR, "churn_analise.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Gráfico salvo: {output_path}")
    print()
