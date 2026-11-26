"""Estende as bordas das grades: ``b`` menor no BM25 e ``max_df`` menor no TF-IDF.

A escolha usa a metade A e considera também as configurações já medidas
(``tuning_bm25_grade2.csv`` e ``tuning_tfidf.csv``). O teste não é lido.

Uso: python -m scripts.tuning_borda
"""

from __future__ import annotations

import pandas as pd

from scripts import tuning_tfidf
from scripts.tuning_bm25 import SAIDA, escolher, por_consulta, resumir, rodar


def main() -> None:
    historico: list[dict] = []

    def registrar(cfg: dict, resultado: pd.DataFrame) -> None:
        linha = cfg | resumir(por_consulta(resultado))
        historico.append(linha)
        pd.DataFrame(historico).to_csv(SAIDA / "tuning_borda.csv", index=False)
        print(
            f"{cfg} | A: R@100={linha['A_recall@100']:.4f} NDCG@10={linha['A_ndcg@10']:.4f}"
            f" | B: R@100={linha['B_recall@100']:.4f} NDCG@10={linha['B_ndcg@10']:.4f}",
            flush=True,
        )

    for k1 in (3.0, 4.0, 6.0, 8.0):
        for b in (0.3, 0.45):
            registrar(
                {"metodo": "bm25", "k1": k1, "b": b},
                rodar("longa_318", k1, b, "contagem_x_idf"),
            )
    for max_df in (0.2, 0.3):
        registrar(
            {"metodo": "tfidf", "max_df": max_df},
            tuning_tfidf.rodar("longa_318", 2, 1, max_df, False, True),
        )

    novas = pd.DataFrame(historico)
    anteriores = pd.read_csv(SAIDA / "tuning_bm25_grade2.csv")
    anteriores = anteriores[anteriores.passo == "4_grade"]
    bm25 = pd.concat([anteriores, novas[novas.metodo == "bm25"]]).to_dict("records")
    v = escolher(bm25)
    print(f"\nFINAL BM25: k1={v['k1']} b={v['b']}")

    anteriores = pd.read_csv(SAIDA / "tuning_tfidf.csv")
    anteriores = anteriores[
        (anteriores.passo == "3_repeticao")
        & (~anteriores.sublinear_doc)
        & anteriores.sublinear_consulta
    ]
    v = escolher(pd.concat([anteriores, novas[novas.metodo == "tfidf"]]).to_dict("records"))
    print(f"FINAL TF-IDF: max_df={v['max_df']}")


if __name__ == "__main__":
    main()
