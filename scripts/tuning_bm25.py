"""Ajuste do BM25 em três passos, usando SOMENTE a validação.

A validação é dividida no tempo em duas metades:

* metade A (mais antiga): escolhe a configuração;
* metade B (mais recente): só confirma se o ganho se mantém em consultas
  que não participaram da escolha (proteção contra "decorar" a validação).

O teste não é lido. Os resultados oficiais em ``artefatos/`` não são alterados.

Uso: python -m scripts.tuning_bm25
"""

from __future__ import annotations

import time

import bm25s
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import config
from src.avaliacao.metricas import avaliar_metodo, bootstrap_ic_matriz
from src.busca._comum import carregar_catalogo_ordenado, selecionar_top_k

SAIDA = config.RAIZ / "docs" / "notas"
STOPWORDS = {"curta_33": "en", "longa_318": sorted(ENGLISH_STOP_WORDS)}
GRADE_K1 = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
GRADE_B = (0.6, 0.75, 0.9, 1.0)
PESOS_CONSULTA = ("contagem", "binario", "contagem_x_idf", "binario_x_idf")
LOTE = 500

ARTEFATOS = config.obter_artefatos()
catalogo = carregar_catalogo_ordenado(ARTEFATOS)
asins = tuple(catalogo["parent_asin"].astype(str))
textos = catalogo["texto"].fillna("").astype(str).tolist()
consultas = pd.read_parquet(ARTEFATOS / "consultas_val.parquet")
consultas = consultas.sort_values(["timestamp", "query_id"]).reset_index(drop=True)
N_CONSULTAS = len(consultas)
METADE_A = np.arange(N_CONSULTAS) < N_CONSULTAS // 2
alvos = consultas["parent_asin"].astype(str).to_numpy()

_tokens: dict[str, tuple] = {}


def tokens(nome: str):
    """Tokeniza catálogo e consultas uma única vez por lista de stopwords."""
    if nome not in _tokens:
        sw = STOPWORDS[nome]
        docs = bm25s.tokenize(textos, stopwords=sw, show_progress=False)
        cons = bm25s.tokenize(
            consultas["texto"].tolist(), stopwords=sw, return_ids=False, show_progress=False
        )
        _tokens[nome] = (docs, cons)
    return _tokens[nome]


def rodar(stop: str, k1: float, b: float, peso: str) -> pd.DataFrame:
    """Devolve o top 100 de todas as consultas de validação para uma configuração."""
    docs, cons = tokens(stop)
    indice = bm25s.BM25(k1=k1, b=b, method="lucene", dtype="float32")
    indice.index(docs, show_progress=False)
    s = indice.scores
    vocab = indice.vocab_dict
    n_vocab = len(s["indptr"]) - 1
    # matriz jogos x palavras já com o peso BM25 de cada palavra em cada jogo
    matriz = sparse.csc_matrix((s["data"], s["indices"], s["indptr"]), shape=(len(asins), n_vocab))
    df = np.diff(s["indptr"])
    idf = np.log(1 + (len(asins) - df + 0.5) / (df + 0.5)).astype(np.float32)

    linhas, colunas = [], []
    for i, palavras in enumerate(cons):
        ids = [vocab[p] for p in palavras if p in vocab and vocab[p] < n_vocab]
        linhas.extend([i] * len(ids))
        colunas.extend(ids)
    q = sparse.csr_matrix(
        (np.ones(len(colunas), dtype=np.float32), (linhas, colunas)),
        shape=(N_CONSULTAS, n_vocab),
    )
    q.sum_duplicates()  # valor = quantas vezes a palavra aparece na consulta
    if peso.startswith("binario"):
        q.data[:] = 1.0
    if peso.endswith("idf"):
        q.data *= idf[q.indices]

    transposta = matriz.T.tocsr()
    saida = []
    for ini in range(0, N_CONSULTAS, LOTE):
        scores = (q[ini : ini + LOTE] @ transposta).toarray()
        for j, linha in enumerate(scores):
            qid = consultas["query_id"].iat[ini + j]
            saida.extend(
                (qid, r.parent_asin, r.posicao, r.score)
                for r in selecionar_top_k(linha, asins, 100)
            )
    return pd.DataFrame(saida, columns=["query_id", "parent_asin", "posicao", "score"])


def por_consulta(res: pd.DataFrame) -> dict[str, np.ndarray]:
    """Métricas de cada consulta, na ordem de ``consultas``."""
    gabarito = consultas[["query_id", "parent_asin"]]
    acertos = gabarito.merge(res[["query_id", "parent_asin", "posicao"]], how="left")
    pos = acertos["posicao"].fillna(np.inf).to_numpy(dtype=float)
    return {
        "recall@10": (pos <= 10).astype(float),
        "recall@100": (pos <= 100).astype(float),
        "ndcg@10": np.where(pos <= 10, 1 / np.log2(pos + 1), 0.0),
        "mrr@10": np.where(pos <= 10, 1 / pos, 0.0),
    }


def resumir(m: dict[str, np.ndarray]) -> dict[str, float]:
    saida = {}
    for nome, v in m.items():
        saida[f"A_{nome}"] = v[METADE_A].mean()
        saida[f"B_{nome}"] = v[~METADE_A].mean()
        saida[f"val_{nome}"] = v.mean()
    return saida


def escolher(candidatos: list[dict]) -> dict:
    """Mesmo critério da T02, aplicado só à metade A."""
    melhor_r = max(c["A_recall@100"] for c in candidatos)
    aptos = [c for c in candidatos if c["A_recall@100"] >= melhor_r - 0.005]
    topo = max(c["A_ndcg@10"] for c in aptos)
    empatados = [c for c in aptos if topo - c["A_ndcg@10"] < 0.0005]
    return max(empatados, key=lambda c: c["A_recall@100"])


def main() -> None:
    t0 = time.time()
    historico: list[dict] = []
    guardado: dict[tuple, tuple[dict, dict]] = {}

    def medir(passo: str, cfg: tuple) -> dict:
        if cfg not in guardado:
            m = por_consulta(rodar(*cfg))
            linha = dict(zip(("stopwords", "k1", "b", "peso_consulta"), cfg)) | resumir(m)
            guardado[cfg] = (linha, m)
        linha = guardado[cfg][0] | {"passo": passo}
        historico.append(linha)
        print(
            f"{passo} {cfg} | A: R@100={linha['A_recall@100']:.4f} NDCG@10={linha['A_ndcg@10']:.4f}"
            f" | {time.time() - t0:.0f}s",
            flush=True,
        )
        return linha

    def cfg_de(c: dict) -> tuple:
        return (c["stopwords"], c["k1"], c["b"], c["peso_consulta"])

    base = ("curta_33", 1.5, 0.75, "contagem")
    medir("0_base", base)

    # Conferência: a configuração base precisa reproduzir o resultado oficial
    oficial = por_consulta(pd.read_parquet(ARTEFATOS / "resultados" / "bm25_val.parquet"))
    for nome, v in guardado[base][1].items():
        assert abs(v.mean() - oficial[nome].mean()) < 5e-4, f"base diverge do oficial em {nome}"
    print("Base reproduz o resultado oficial.", flush=True)

    vencedor = escolher([medir("1_stopwords", (s, 1.5, 0.75, "contagem")) for s in STOPWORDS])
    sw = vencedor["stopwords"]
    vencedor = escolher(
        [medir("2_grade", (sw, k1, b, "contagem")) for k1 in GRADE_K1 for b in GRADE_B]
        + [vencedor]
    )
    _, k1, b, _ = cfg_de(vencedor)
    vencedor = escolher([medir("3_peso_consulta", (sw, k1, b, p)) for p in PESOS_CONSULTA])
    final = cfg_de(vencedor)
    print("\nEscolhida na metade A:", final)

    pd.DataFrame(historico).to_csv(SAIDA / "tuning_bm25.csv", index=False)

    tfidf = por_consulta(pd.read_parquet(ARTEFATOS / "resultados" / "tfidf_val.parquet"))
    comparacao = {"bm25_original": oficial, "bm25_ajustado": guardado[final][1], "tfidf": tfidf}
    print("\n== Comparação (A = escolha, B = confirmação) ==")
    print(pd.DataFrame({n: resumir(m) for n, m in comparacao.items()}).round(4).to_string())

    print("\n== Diferença pareada na metade B, IC 95% ==")
    for outro in ("bm25_original", "tfidf"):
        for met in ("recall@100", "ndcg@10"):
            d = (comparacao["bm25_ajustado"][met] - comparacao[outro][met])[~METADE_A]
            inf, sup = bootstrap_ic_matriz(d[:, None])
            print(f"ajustado - {outro} | {met}: {d.mean():+.4f} [{inf[0]:+.4f}; {sup[0]:+.4f}]")

    print("\n== Segmentos e qualidade da lista (validação inteira) ==")
    res_final = rodar(*final)
    pop = pd.read_parquet(ARTEFATOS / "popularidade.parquet")
    tab = avaliar_metodo("bm25_ajustado", "val", catalogo, consultas, pop, res_final)
    tab = tab[
        ((tab.metrica.isin(["recall"])) & (tab.k == 100))
        | ((tab.metrica.isin(["ndcg", "cobertura", "diversidade", "novidade"])) & (tab.k == 10))
    ]
    print(tab.pivot_table(index="segmento", columns=["metrica", "k"], values="valor").round(4).to_string())
    suspeitos = set(pd.read_parquet(ARTEFATOS / "itens_suspeitos.parquet")["parent_asin"])
    for k in (10, 100):
        fr = res_final[res_final.posicao <= k]["parent_asin"].isin(suspeitos).mean()
        print(f"Posições suspeitas no top {k}: {fr:.2%}")
    print(f"\nTempo total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
