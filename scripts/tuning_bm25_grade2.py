"""Repete a grade de k1 e b do BM25 com o peso de consulta escolhido (contagem x IDF).

Mesmas regras de ``scripts/tuning_bm25.py``: escolhe na metade A da validação e
confirma na metade B. Se o par (k1, b) mudar, compara os pesos de consulta mais
uma única vez. O teste não é lido.

Uso: python -m scripts.tuning_bm25_grade2
"""

from __future__ import annotations

import pandas as pd

from scripts.tuning_bm25 import (
    GRADE_B,
    GRADE_K1,
    PESOS_CONSULTA,
    SAIDA,
    escolher,
    por_consulta,
    resumir,
    rodar,
)

CHAVES = ("stopwords", "k1", "b", "peso_consulta")


def main() -> None:
    historico: list[dict] = []

    def medir(passo: str, cfg: tuple) -> dict:
        linha = dict(zip(CHAVES, cfg)) | resumir(por_consulta(rodar(*cfg))) | {"passo": passo}
        historico.append(linha)
        pd.DataFrame(historico).to_csv(SAIDA / "tuning_bm25_grade2.csv", index=False)
        print(
            f"{passo} {cfg} | A: R@100={linha['A_recall@100']:.4f} NDCG@10={linha['A_ndcg@10']:.4f}"
            f" | B: R@100={linha['B_recall@100']:.4f} NDCG@10={linha['B_ndcg@10']:.4f}",
            flush=True,
        )
        return linha

    grade = [
        medir("4_grade", ("longa_318", k1, b, "contagem_x_idf"))
        for k1 in GRADE_K1
        for b in GRADE_B
    ]
    vencedor = escolher(grade)
    par = (vencedor["k1"], vencedor["b"])
    if par != (4.0, 0.75):
        outros = [
            medir("5_peso", ("longa_318", *par, p)) for p in PESOS_CONSULTA if p != "contagem_x_idf"
        ]
        vencedor = escolher(outros + [vencedor])
    print("\nFINAL BM25 (escolhido em A):", {c: vencedor[c] for c in CHAVES})


if __name__ == "__main__":
    main()
