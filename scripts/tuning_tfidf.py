"""Rodada extra de ajuste do TF-IDF, SOMENTE na validação.

Mesmas regras do ajuste do BM25: busca em grade em etapas, escolha na metade A
da validação e confirmação na metade B. O teste não é lido.

Uso: python -m scripts.tuning_tfidf
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from bm25s.stopwords import STOPWORDS_EN
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from scripts.tuning_bm25 import (
    ARTEFATOS,
    LOTE,
    SAIDA,
    asins,
    consultas,
    escolher,
    por_consulta,
    resumir,
    textos,
)
from src.busca._comum import selecionar_top_k

STOPWORDS = {"longa_318": "english", "curta_33": list(STOPWORDS_EN)}
GRADE_MIN_DF = (1, 2, 3, 5)
GRADE_NGRAM = (1, 2)
GRADE_MAX_DF = (1.0, 0.5)
CHAVES = ("stopwords", "ngram_max", "min_df", "max_df", "sublinear_doc", "sublinear_consulta")

_contagens: dict[tuple, tuple] = {}


def rodar(stop: str, ngram: int, min_df: int, max_df: float, sub_d: bool, sub_q: bool) -> pd.DataFrame:
    """Devolve o top 100 de todas as consultas de validação para uma configuração."""
    chave = (stop, ngram, min_df, max_df)
    if chave not in _contagens:
        _contagens.clear()  # guarda só a última, para poupar memória
        vet = CountVectorizer(
            stop_words=STOPWORDS[stop], ngram_range=(1, ngram),
            min_df=min_df, max_df=max_df, dtype=np.float32,
        )
        _contagens[chave] = (vet.fit_transform(textos), vet.transform(consultas["texto"]))
    docs, cons = _contagens[chave]
    matriz = TfidfTransformer(sublinear_tf=sub_d).fit(docs)
    consulta_pesos = TfidfTransformer(sublinear_tf=sub_q).fit(docs)  # mesmo IDF do catálogo
    transposta = matriz.transform(docs).astype(np.float32).T.tocsr()
    q = consulta_pesos.transform(cons).astype(np.float32).tocsr()

    saida = []
    for ini in range(0, len(consultas), LOTE):
        scores = (q[ini : ini + LOTE] @ transposta).toarray()
        for j, linha in enumerate(scores):
            qid = consultas["query_id"].iat[ini + j]
            saida.extend(
                (qid, r.parent_asin, r.posicao, r.score)
                for r in selecionar_top_k(linha, asins, 100)
            )
    return pd.DataFrame(saida, columns=["query_id", "parent_asin", "posicao", "score"])


def main() -> None:
    historico: list[dict] = []
    guardado: dict[tuple, tuple[dict, dict]] = {}

    def medir(passo: str, cfg: tuple) -> dict:
        if cfg not in guardado:
            m = por_consulta(rodar(*cfg))
            guardado[cfg] = (dict(zip(CHAVES, cfg)) | resumir(m), m)
        linha = guardado[cfg][0] | {"passo": passo}
        historico.append(linha)
        pd.DataFrame(historico).to_csv(SAIDA / "tuning_tfidf.csv", index=False)
        print(
            f"{passo} {cfg} | A: R@100={linha['A_recall@100']:.4f} NDCG@10={linha['A_ndcg@10']:.4f}"
            f" | B: R@100={linha['B_recall@100']:.4f} NDCG@10={linha['B_ndcg@10']:.4f}",
            flush=True,
        )
        return linha

    def cfg_de(c: dict) -> tuple:
        return tuple(c[k] for k in CHAVES)

    base = ("longa_318", 2, 2, 1.0, False, False)
    medir("0_base", base)
    oficial = por_consulta(pd.read_parquet(ARTEFATOS / "resultados" / "tfidf_val.parquet"))
    for nome, v in guardado[base][1].items():
        assert abs(v.mean() - oficial[nome].mean()) < 5e-4, f"base diverge do oficial em {nome}"
    print("Base reproduz o resultado oficial.", flush=True)

    v = escolher([medir("1_stopwords", (s, *base[1:])) for s in STOPWORDS])
    sw = v["stopwords"]
    v = escolher(
        [
            medir("2_vocabulario", (sw, n, mn, mx, False, False))
            for n in GRADE_NGRAM
            for mn in GRADE_MIN_DF
            for mx in GRADE_MAX_DF
        ]
        + [v]
    )
    vocab = cfg_de(v)[:4]
    v = escolher(
        [medir("3_repeticao", (*vocab, d, q)) for d in (False, True) for q in (False, True)]
    )
    print("\nFINAL TF-IDF (escolhido em A):", dict(zip(CHAVES, cfg_de(v))))


if __name__ == "__main__":
    main()
