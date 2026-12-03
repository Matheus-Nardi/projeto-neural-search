"""Teste A/B entre métodos na validação (seção 7.3 do relatório).

Compara A e B sobre as mesmas consultas: diferença B - A por consulta, com IC de 95%
por bootstrap pareado. Uso: .venv/bin/python scripts/teste_ab.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.avaliacao.metricas import bootstrap_ic_matriz  # noqa: E402

ART = RAIZ / "artefatos"
SEM, COM = ART / "resultados", ART / "com_reviews_uteis" / "resultados"
COMPARACOES = [  # (A, B)
    (("Popularidade", SEM / "popularidade_val.parquet"), ("TF-IDF", SEM / "tfidf_val.parquet")),
    (("TF-IDF", SEM / "tfidf_val.parquet"), ("BM25", SEM / "bm25_val.parquet")),
    (("TF-IDF", SEM / "tfidf_val.parquet"), ("TF-IDF com avaliações", COM / "tfidf_val.parquet")),
    (("BM25", SEM / "bm25_val.parquet"), ("BM25 com avaliações", COM / "bm25_val.parquet")),
    (("TF-IDF com avaliações", COM / "tfidf_val.parquet"), ("BM25 com avaliações", COM / "bm25_val.parquet")),
]

consultas = pd.read_parquet(ART / "consultas_val.parquet", columns=["query_id", "parent_asin", "item_novo"])


def por_consulta(caminho):
    """Matriz (n, 2): Recall@100 e NDCG@10 de cada consulta (um item relevante)."""
    res = pd.read_parquet(caminho, columns=["query_id", "parent_asin", "posicao"])
    pos = consultas.merge(res, on=["query_id", "parent_asin"], how="left")["posicao"].to_numpy(float)
    recall = (pos <= 100).astype(float)
    ndcg = np.where(pos <= 10, 1 / np.log2(np.nan_to_num(pos, nan=1000) + 1), 0.0)
    return np.column_stack([recall, ndcg])


for (nome_a, arq_a), (nome_b, arq_b) in COMPARACOES:
    a, b = por_consulta(arq_a), por_consulta(arq_b)
    for segmento, mascara in [("todas", np.ones(len(consultas), bool)),
                              ("conhecidos", ~consultas.item_novo.to_numpy()),
                              ("novos", consultas.item_novo.to_numpy())]:
        inf, sup = bootstrap_ic_matriz((b - a)[mascara], n_bootstrap=1000, nivel=0.95, seed=42)
        for i, metrica in enumerate(["Recall@100", "NDCG@10"]):
            print(f"{nome_a} | {nome_b} | {segmento} | {mascara.sum()} | {metrica} | "
                  f"{a[mascara, i].mean():.4f} | {b[mascara, i].mean():.4f} | "
                  f"{(b - a)[mascara, i].mean():+.4f} [{np.atleast_1d(inf)[i]:+.4f}; {np.atleast_1d(sup)[i]:+.4f}]")
