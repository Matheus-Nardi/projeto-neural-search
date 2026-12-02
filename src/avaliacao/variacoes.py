"""Rodada ampla de comparação na VALIDAÇÃO (I03): popularidade, TF-IDF, BM25, BGE-M3 e fusões.

Regras, iguais para todos os métodos:
- só reviews do TREINO entram no texto do jogo, na popularidade e no aprendizado; o TESTE nunca é lido;
- cada rodada muda uma coisa em relação à rodada "pai" (coluna ``pai``);
- quando há parâmetro a escolher, escolhe-se o maior Recall@100 (empate: NDCG@10) na metade A
  (as consultas mais antigas da validação); a metade B só confirma;
- métricas oficiais (``metricas.avaliar_metodo``) e diferença PAREADA contra o pai e contra a F2.

Só CPU. Latência NÃO é medida aqui (o treino divide a máquina).

Saídas em ``artefatos/variacoes/``: rodadas.csv, metricas.csv, grades.csv, topos/{id}.npy.
Retomável: o topo já gravado não é refeito (``--refazer ID ...`` força).

Uso: python -m src.avaliacao.variacoes [--so B1 B2] [--procs 8]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bm25s
import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from bm25s.stopwords import STOPWORDS_EN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src import config
from src.avaliacao.com_reviews import METRICAS, _bootstrap_pareado, _series_por_consulta
from src.avaliacao.metricas import IndiceDiversidadeTFIDF, avaliar_metodo, calcular_novidade_por_item
from src.busca import hibrido
from src.dados.texto import limpar_html

ART = config.ARTEFATOS
DIR = ART / "variacoes"
K = 100
PADRAO_PALAVRA = r"(?u)\b\w\w+\b"
PARADAS = sorted(ENGLISH_STOP_WORDS)
FRAC_NOVO_TESTE = 6299 / 12085          # composição do teste (docs/notas/T01.md); não lê o teste
G: dict = {}                             # dados compartilhados com os processos filhos (fork)
SPLIT = "val"                            # "test" só com --split test: aplica os parâmetros escolhidos na val, sem métricas


# ------------------------------------------------------------------ dados
def reviews_treino() -> pd.DataFrame:
    """Reviews de treino dos jogos do catálogo, deduplicadas como na T01 (texto nulo se < 100 caracteres)."""
    cache = DIR / "reviews_treino.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    arq = config.RAW / "Video_Games.jsonl.gz"
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'; SET threads=6")
    con.execute(f"SET temp_directory='{(DIR / 'duckdb_tmp').as_posix()}'")
    con.register("cat", pd.read_parquet(ART / "catalogo.parquet")[["parent_asin"]])
    df = con.execute(f"""
        WITH r AS (SELECT user_id, parent_asin, asin, CAST(round(rating) AS INT) nota, timestamp,
                          coalesce(text, '') texto
                   FROM read_json('{arq.as_posix()}', format='newline_delimited',
                        columns={{'user_id':'VARCHAR','parent_asin':'VARCHAR','asin':'VARCHAR',
                                  'rating':'DOUBLE','timestamp':'BIGINT','text':'VARCHAR'}})),
        d AS (SELECT * FROM r QUALIFY row_number() OVER (
                  PARTITION BY user_id, parent_asin, texto ORDER BY timestamp, nota, asin) = 1)
        SELECT parent_asin, nota, timestamp, CASE WHEN length(texto) >= 100 THEN texto END texto
        FROM d JOIN cat USING (parent_asin) WHERE timestamp < {config.TS_FIM_TREINO}
        ORDER BY parent_asin, timestamp, user_id, texto""").df()
    df["texto"] = [limpar_html(t) if isinstance(t, str) else None for t in df["texto"]]
    df.to_parquet(cache, index=False)
    return df


def juntar(df: pd.DataFrame, ids: np.ndarray) -> list[str]:
    g = df.groupby("parent_asin", sort=False)["texto"].apply(" ".join).to_dict()
    return [g.get(a, "") for a in ids]


def preparar() -> None:
    cat = pd.read_parquet(ART / "catalogo.parquet").sort_values("parent_asin").reset_index(drop=True)
    ids = cat["parent_asin"].astype(str).to_numpy()
    ix = {a: i for i, a in enumerate(ids)}
    val = pd.read_parquet(ART / f"consultas_{SPLIT}.parquet")
    val = val.sort_values(["timestamp", "query_id"]).reset_index(drop=True)
    rev = reviews_treino()
    com = rev[rev["texto"].notna()]
    seg = pd.read_parquet(ART / "com_reviews_uteis" / "segmentos.parquet")
    seg = seg[seg["parte"] == "review"].sort_values(["parent_asin", "ordem"])
    par = pd.read_parquet(ART / "treino" / "pares_lim50.parquet", columns=["parent_asin", "texto"])
    campos = {"meta": cat["texto"].fillna("").astype(str).tolist(), "r10": juntar(seg, ids),
              "r50": juntar(par, ids), "todas": juntar(com, ids), "pos": juntar(com[com["nota"] >= 4], ids)}
    so_val = SPLIT == "val"                # no teste nem o jogo relevante é lido aqui
    G.update(cat=cat, ids=ids, ix=ix, val=val, alvo=np.array([ix[a] for a in val["parent_asin"]]) if so_val else None,
             novo=val["item_novo"].to_numpy(bool) if so_val else None, A=np.arange(len(val)) < len(val) // 2, campos=campos,
             n_reviews={"r10": len(seg), "r50": len(par), "todas": len(com), "pos": int((com["nota"] >= 4).sum())})
    cache = DIR / "matrizes"
    if not (cache / "ok").exists():
        cache.mkdir(parents=True, exist_ok=True)
        cv = CountVectorizer(token_pattern=PADRAO_PALAVRA, stop_words=PARADAS, dtype=np.float32)
        cv.fit(campos["meta"] + campos["todas"] + campos["r10"])
        for c, t in campos.items():
            sp.save_npz(cache / f"uni_{c}.npz", cv.transform(t).tocsr())
        sp.save_npz(cache / "uni_Q.npz", cv.transform(val["texto"]).tocsr())
        json.dump({k: int(v) for k, v in cv.vocabulary_.items()}, open(cache / "vocab.json", "w"))
        # uni + bigramas, como o TF-IDF oficial; com todas as reviews, só termos em 2+ jogos (memória)
        for c, textos, mdf in (("meta", campos["meta"], 1),
                               ("r10", [f"{a} {b}" if b else a for a, b in zip(campos["meta"], campos["r10"])], 1),
                               ("todas", [f"{a} {b}" if b else a for a, b in zip(campos["meta"], campos["todas"])], 2)):
            c2 = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=mdf, dtype=np.float32)
            sp.save_npz(cache / f"bi_{c}.npz", c2.fit_transform(textos).tocsr())
            sp.save_npz(cache / f"biQ_{c}.npz", c2.transform(val["texto"]).tocsr())
            np.save(cache / f"biE_{c}.npy", np.array([" " in t for t in c2.get_feature_names_out()]))
            print("bigramas", c, "ok", flush=True)
        c3 = CountVectorizer(token_pattern=PADRAO_PALAVRA, stop_words=list(STOPWORDS_EN), dtype=np.float32)
        sp.save_npz(cache / "s33_meta.npz", c3.fit_transform(campos["meta"]).tocsr())
        sp.save_npz(cache / "s33_Q.npz", c3.transform(val["texto"]).tocsr())
        (cache / "ok").touch()
    G["X"] = {c: sp.load_npz(cache / f"uni_{c}.npz") for c in campos}
    G["Q"] = sp.load_npz(cache / "uni_Q.npz")
    G["vocab"] = json.load(open(cache / "vocab.json"))
    if SPLIT != "val":                   # mesmo vocabulário e stopwords do ajuste na validação
        arq = cache / f"uni_Q_{SPLIT}.npz"
        if not arq.exists():
            cvq = CountVectorizer(token_pattern=PADRAO_PALAVRA, stop_words=PARADAS, vocabulary=G["vocab"], dtype=np.float32)
            sp.save_npz(arq, cvq.transform(val["texto"]).tocsr())
        G["Q"] = sp.load_npz(arq)
    G["cache"] = cache
    fim = config.TS_FIM_TREINO
    G["pop"] = {d: contar(rev, fim - d * 86_400_000) for d in (30, 90, 365, 730)}
    G["pop"][0] = contar(rev, -1)
    G["idade"] = ((fim - rev["timestamp"].to_numpy()) / 86_400_000, np.array([ix[a] for a in rev["parent_asin"]]))


def contar(rev: pd.DataFrame, desde: int) -> np.ndarray:
    c = rev.loc[rev["timestamp"] >= desde, "parent_asin"].value_counts()
    return c.reindex(G["ids"]).fillna(0).to_numpy(np.float32)


# ------------------------------------------------------------------ ordenação e pontuação
def top_k(linhas: np.ndarray, so_positivos: bool = True) -> np.ndarray:
    """Top 100 por linha, empate pelo menor índice (= menor ``parent_asin``); -1 = sem resultado."""
    folga = min(K + 100, linhas.shape[1] - 1)
    t = np.sort(np.argpartition(-linhas, folga, axis=1)[:, :folga], axis=1)
    s = np.take_along_axis(linhas, t, 1)
    o = np.argsort(-s, axis=1, kind="stable")[:, :K]
    out = np.take_along_axis(t, o, 1).astype(np.int32)
    if so_positivos:
        out[np.take_along_axis(s, o, 1) <= 0] = -1
    return out


def topo_esparso(W: sp.csr_matrix, Q: sp.csr_matrix, mult: np.ndarray | None = None) -> np.ndarray:
    WT = W.T.tocsr()
    saida = []
    for i in range(0, Q.shape[0], 400):
        s = (Q[i:i + 400] @ WT).toarray()
        if mult is not None:
            s *= mult[None, :]
        saida.append(top_k(s))
    return np.concatenate(saida)


def fator_pop(dias: int, alfa: float) -> np.ndarray | None:
    return None if not alfa else (1 + alfa * np.log1p(G["pop"][dias])).astype(np.float32)


def idf(M: sp.csr_matrix) -> np.ndarray:
    df, n = np.bincount(M.indices, minlength=M.shape[1]), M.shape[0]
    return np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)


def por_tamanho(M: sp.csr_matrix, b: float) -> sp.csr_matrix:
    """Divide a contagem pelo fator de tamanho do BM25: 1 - b + b * tamanho / tamanho médio."""
    dl = np.asarray(M.sum(1)).ravel()
    f = np.zeros(len(dl), np.float32)
    f[dl > 0] = 1 / (1 - b + b * dl[dl > 0] / dl[dl > 0].mean())
    return (sp.diags(f) @ M).tocsr()


def bm25(M, Q, k1, b, *, idf_consulta=True, T=None, razao=None, mult=None, so_matriz=False):
    """BM25 (lucene); ``T`` = contagem já normalizada (campos separados); ``razao`` = peso aprendido por palavra."""
    T = (por_tamanho(M, b) if T is None else T).copy()
    p = idf(M)
    T.data = T.data / (T.data + k1) * p[T.indices]
    q = Q.copy()
    w = p if idf_consulta else np.ones_like(p)
    q.data = q.data * (w if razao is None else w * razao)[q.indices]
    return (T, q) if so_matriz else topo_esparso(T, q, mult)


def texto(*campos: str) -> sp.csr_matrix:
    m = G["X"][campos[0]]
    for c in campos[1:]:
        m = m + G["X"][c]
    m = m.tocsr()
    m.sort_indices()
    return m


def radical(p: str) -> str:
    """S-stemmer (Harman, 1991): só remove plural do inglês."""
    if p.endswith("ies") and not p.endswith(("eies", "aies")):
        return p[:-3] + "y"
    if p.endswith("es") and not p.endswith(("aes", "ees", "oes")):
        return p[:-1]
    if p.endswith("s") and not p.endswith(("us", "ss")):
        return p[:-1]
    return p


def juntar_radicais(M: sp.csr_matrix) -> sp.csr_matrix:
    v = G["vocab"]
    nomes = sorted({radical(p) for p in v})
    pos = {p: i for i, p in enumerate(nomes)}
    lin, col = zip(*((i, pos[radical(p)]) for p, i in v.items()))
    S = sp.csr_matrix((np.ones(len(lin), np.float32), (lin, col)), shape=(len(v), len(nomes)))
    r = (M @ S).tocsr()
    r.sort_indices()
    return r


def tfidf(c, max_df, sub_doc, mult=None):
    """TF-IDF oficial (uni + bigramas, cosseno, sublinear na consulta) sobre as contagens ``bi_{c}``."""
    M, Q = sp.load_npz(G["cache"] / f"bi_{c}.npz"), sp.load_npz(G["cache"] / f"biQ_{c}.npz")
    n = M.shape[0]
    df = np.bincount(M.indices, minlength=M.shape[1])
    ok = df <= max_df * n
    M, Q, df = M[:, ok], Q[:, ok], df[ok]
    p = (np.log((1 + n) / (1 + df)) + 1).astype(np.float32)

    def pesar(m, sub):
        m = m.tocsr().copy()
        m.data = (1 + np.log(m.data) if sub else m.data) * p[m.indices]
        nr = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
        return (sp.diags(np.divide(1, nr, out=np.zeros_like(nr), where=nr > 0).astype(np.float32)) @ m).tocsr()
    return topo_esparso(pesar(M, sub_doc), pesar(Q, True), mult)


# ------------------------------------------------------------------ peso por palavra aprendido ("ajuste" do BM25)
def aprender_pesos(epocas: int = 3, lr: float = 0.03, lote: int = 384) -> dict[int, np.ndarray]:
    """Razão aprendido/inicial de cada palavra ao fim de cada época.

    Mesmos 301.799 pares e 3 negativos da rodada F, mesma perda (softmax no lote). Só metadados no
    texto do jogo. score = soma de peso[palavra] * repetições na consulta * saturação do BM25 no jogo.
    """
    arqs = {e: DIR / f"pesos_ep{e}.npy" for e in range(1, epocas + 1)}
    if all(a.exists() for a in arqs.values()):
        return {e: np.load(a) for e, a in arqs.items()}
    cv = CountVectorizer(token_pattern=PADRAO_PALAVRA, stop_words=PARADAS, vocabulary=G["vocab"], dtype=np.float32)
    P = pd.read_parquet(ART / "treino" / "pares_lim50_neg3_A.parquet",
                        columns=["parent_asin", "texto", "neg_1", "neg_2", "neg_3"])
    QP = cv.transform(P["texto"]).tocsr()
    QP.data = np.minimum(QP.data, 5)
    pos = P["parent_asin"].map(G["ix"]).to_numpy()
    neg = np.stack([P[f"neg_{i}"].map(G["ix"]).to_numpy() for i in (1, 2, 3)], 1)
    D = por_tamanho(texto("meta"), 0.6)
    D.data = D.data / (D.data + 4.0)
    p = idf(texto("meta")).astype(np.float64)
    th0 = np.log(np.maximum(p, 1e-3) ** 2)
    th, m1, m2 = th0.copy(), np.zeros_like(th0), np.zeros_like(th0)
    esc, e1, e2, t, rng = np.log(0.15), 0.0, 0.0, 0, np.random.default_rng(42)
    for ep in range(1, epocas + 1):
        perm, perdas = rng.permutation(len(P)), []
        for b in range(0, len(perm) - lote, lote):
            i = perm[b:b + lote]
            i = i[np.unique(pos[i], return_index=True)[1]]            # sem jogo repetido no lote
            q, cand, n = QP[i], np.concatenate([pos[i], neg[i].ravel()]), len(i)
            d = D[cand]
            cols = np.unique(q.indices)
            q, d, w = q[:, cols], d[:, cols], np.exp(th[cols])
            q = (sp.diags(1 / np.sqrt(np.maximum(np.asarray(q.sum(1)).ravel(), 1))) @ q).tocsr()
            s = np.asarray(((q @ sp.diags(w)) @ d.T).todense())
            z = s * np.exp(esc)
            igual = cand[None, :] == cand[:n, None]                   # outra cópia do próprio jogo não é negativo
            igual[np.arange(n), np.arange(n)] = False
            z[igual] = -1e9
            z -= z.max(1, keepdims=True)
            g = np.exp(z)
            g /= g.sum(1, keepdims=True)
            perdas.append(-np.log(g[np.arange(n), np.arange(n)] + 1e-12).mean())
            g[np.arange(n), np.arange(n)] -= 1
            g /= n
            ge = (g * s).sum() * np.exp(esc)
            gw = np.asarray(q.multiply(d.T.dot((g * np.exp(esc)).T).T).sum(0)).ravel() * w + 1e-6 * (th[cols] - th0[cols])
            t += 1
            m1[cols] = .9 * m1[cols] + .1 * gw
            m2[cols] = .999 * m2[cols] + .001 * gw ** 2
            th[cols] -= lr * (m1[cols] / (1 - .9 ** t)) / (np.sqrt(m2[cols] / (1 - .999 ** t)) + 1e-8)
            e1, e2 = .9 * e1 + .1 * ge, .999 * e2 + .001 * ge ** 2
            esc -= .02 * (e1 / (1 - .9 ** t)) / (np.sqrt(e2 / (1 - .999 ** t)) + 1e-8)
        np.save(arqs[ep], np.exp(th - th0).astype(np.float32))
        print(f"pesos por palavra: época {ep}, perda {np.mean(perdas):.3f}", flush=True)
    return {e: np.load(a) for e, a in arqs.items()}


# ------------------------------------------------------------------ neural (vetores já exportados) e fusão
def vetores(nome: str) -> tuple[np.ndarray, np.ndarray]:
    v = ART / "vetores"
    d, q = np.load(v / f"{nome}_catalogo.npy"), np.load(v / f"{nome}_{SPLIT}.npy")
    assert (pd.read_parquet(v / f"{nome}_catalogo_ids.parquet")["id"].to_numpy() == G["ids"]).all()
    qi = {x: i for i, x in enumerate(pd.read_parquet(v / f"{nome}_{SPLIT}_ids.parquet")["id"])}
    return q[[qi[x] for x in G["val"]["query_id"]]], d


def denso(nomes, pesos=(1.0,), dias=0, alfa=0.0):
    """Cosseno (média ponderada se houver mais de um conjunto de vetores) + alfa * ln(1 + reviews recentes)."""
    vs = [vetores(n) for n in nomes]
    bonus = alfa * np.log1p(G["pop"][dias]) if alfa else 0.0
    saida = []
    for i in range(0, len(G["val"]), 400):
        s = sum(p * (q[i:i + 400] @ d.T) for p, (q, d) in zip(pesos, vs))
        saida.append(top_k(s + bonus, so_positivos=False))
    return np.concatenate(saida)


def topo_do_treino(rodada: str) -> np.ndarray:
    """Top 100 gravado pelo treino no melhor checkpoint, levado para a ordem daqui."""
    if SPLIT != "val":                   # o treino só avaliou a validação: no teste, os vetores exportados
        return denso([{"F2": "bge_ft2"}[rodada]])
    t = np.load(ART / "treino" / f"rodada_{rodada}" / "melhor_topo_val.npy")
    cat = pd.read_parquet(ART / "catalogo.parquet")["parent_asin"].astype(str).map(G["ix"]).to_numpy()
    li = {q: i for i, q in enumerate(pd.read_parquet(ART / "consultas_val.parquet")["query_id"])}
    return cat[t[[li[q] for q in G["val"]["query_id"]]]].astype(np.int32)


def em_resultados(t: np.ndarray) -> pd.DataFrame:
    n, k = t.shape
    df = pd.DataFrame({"query_id": np.repeat(G["val"]["query_id"].astype(str).to_numpy(), k), "i": t.ravel(),
                       "posicao": np.tile(np.arange(1, k + 1, dtype=np.int64), n),
                       "score": np.tile(np.arange(k, 0, -1, dtype=np.float64), n)})
    df = df[df["i"] >= 0]
    df.insert(1, "parent_asin", G["ids"][df.pop("i").to_numpy()])
    return df.reset_index(drop=True)


def fusao(ids, c, w):
    """RRF: a 1ª lista tem peso 1; as demais, peso ``w``. Usa o top 100 de cada lista."""
    tab = hibrido.tabela_posicoes([em_resultados(ler_topo(i)) for i in ids])
    r = hibrido.ranquear(tab, c=c, pesos=[1.0] + [w] * (len(ids) - 1))
    t = np.full((len(G["val"]), K), -1, np.int32)
    qi = {q: i for i, q in enumerate(G["val"]["query_id"].astype(str))}
    t[r["query_id"].map(qi).to_numpy(), r["posicao"].to_numpy() - 1] = r["parent_asin"].map(G["ix"]).to_numpy()
    return t


def ler_topo(i: str) -> np.ndarray:
    return np.load(pasta_topos() / f"{i}.npy")


def pasta_topos() -> Path:
    return DIR / ("topos" if SPLIT == "val" else f"topos_{SPLIT}")


def ordem_fixa(s: np.ndarray) -> np.ndarray:
    o = np.lexsort((np.arange(len(s)), -s))[:K].astype(np.int32)
    return np.broadcast_to(o, (len(G["val"]), K)).copy()


# ------------------------------------------------------------------ as rodadas
def montar_rodadas() -> list[dict]:
    R: list[dict] = []

    def add(id, familia, nome, pai, muda, texto_jogo, fn, grade=({},)):
        R.append(dict(id=id, familia=familia, nome=nome, pai=pai, muda=muda, texto_jogo=texto_jogo,
                      fn=fn, grade=[dict(g) for g in grade]))
    META, R10 = "metadados (título + features + descrição)", "metadados + até 10 reviews (180.013 no total, 500 caracteres)"
    R50 = "metadados + até 50 reviews nota 4-5 (as 301.799 da rodada F), inteiras"
    TODAS = "metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras"
    POS = "metadados + todas as reviews do treino nota 4-5, inteiras"
    NADA = "não usa o texto"
    pops = [dict(dias=d, alfa=a) for d in (30, 90, 365) for a in (0.1, 0.2, 0.4, 0.8)]
    k1b = [dict(k1=k, b=b) for k in (2., 4., 8., 16., 32.) for b in (.4, .6, .8, 1.)]
    campos = [dict(k1=k, w=w, br=b) for k in (2., 4., 8., 16.) for w in (.1, .25, .5, 1.) for b in (.3, .6, .9)]

    # --- popularidade
    P = "Popularidade"
    add("P0", P, "total (oficial)", None, "conta todas as reviews do treino", NADA, lambda: ordem_fixa(G["pop"][0]))
    for i, d in enumerate((30, 90, 365, 730), 1):
        add(f"P{i}", P, f"últimos {d} dias", "P0", f"conta só os {d} dias finais do treino", NADA,
            lambda d=d: ordem_fixa(G["pop"][d]))

    def decai(meia):
        idade, i = G["idade"]
        return ordem_fixa(np.bincount(i, weights=0.5 ** (idade / meia), minlength=len(G["ids"])))
    add("P5", P, "decaimento no tempo", "P0", "cada review vale metade a cada `meia` dias", NADA, decai,
        [dict(meia=m) for m in (7, 15, 30, 60, 120, 240)])

    # --- TF-IDF
    T, oficial = "TF-IDF", dict(max_df=.3, sub_doc=False)
    tg = [dict(max_df=m, sub_doc=s) for m in (.05, .1, .2, .3, .5) for s in (False, True)]
    add("T0", T, "oficial", None, "uni e bigramas, 318 stopwords, max_df 0,3 (T02)", META, lambda: tfidf("meta", **oficial))
    add("T1", T, "+ 10 reviews", "T0", "texto do jogo", R10, lambda: tfidf("r10", **oficial))
    add("T2", T, "+ 10 reviews, reajustado", "T1", "`max_df` e `sub_doc`", R10, lambda **g: tfidf("r10", **g), tg)
    add("T3", T, "+ todas as reviews", "T0", "texto do jogo (termos em 2+ jogos, por memória)", TODAS, lambda: tfidf("todas", **oficial))
    add("T4", T, "+ todas, reajustado", "T3", "`max_df` e `sub_doc`", TODAS, lambda **g: tfidf("todas", **g), tg)
    add("T5", T, "+ popularidade recente", "T0", "score × (1 + alfa·ln(1 + reviews dos últimos dias))", META,
        lambda dias, alfa: tfidf("meta", **oficial, mult=fator_pop(dias, alfa)), pops)
    add("T6", T, "+ todas + popularidade", "T4", "popularidade recente sobre a melhor T4", TODAS,
        lambda dias, alfa: tfidf("todas", **escolhido("T4"), mult=fator_pop(dias, alfa)), pops)

    # --- BM25
    B = "BM25"
    def s33():
        return bm25(sp.load_npz(G["cache"] / "s33_meta.npz"), sp.load_npz(G["cache"] / "s33_Q.npz"), 1.5, .75, idf_consulta=False)
    add("B0", B, "padrão da biblioteca", None, "33 stopwords, k1 1,5, b 0,75, sem IDF na consulta", META, s33)
    add("B1", B, "oficial", "B0", "318 stopwords, k1 4, b 0,6, IDF na consulta (T02)", META, lambda: bm25(texto("meta"), G["Q"], 4., .6))

    def plural(k1, b):
        return bm25(juntar_radicais(texto("meta")), juntar_radicais(G["Q"]), k1, b)
    add("B2", B, "sem plural (S-stemmer)", "B1", "'games' e 'game' viram a mesma palavra", META, plural, [dict(k1=4., b=.6)])

    def bigr(w):
        M, Q = sp.load_npz(G["cache"] / "bi_meta.npz"), sp.load_npz(G["cache"] / "biQ_meta.npz")
        e = np.load(G["cache"] / "biE_meta.npy")
        W, q = bm25(M[:, e], Q[:, e], 4., .6, so_matriz=True)
        q.data *= w
        W1, q1 = bm25(texto("meta"), G["Q"], 4., .6, so_matriz=True)
        return topo_esparso(sp.hstack([W1, W]).tocsr(), sp.hstack([q1, q]).tocsr())
    add("B3", B, "+ bigramas", "B1", "soma w × BM25 dos pares de palavras", META, bigr, [dict(w=w) for w in (.05, .1, .25, .5, 1.)])
    add("B4", B, "peso por palavra aprendido", "B1", "pesos treinados nos pares da F (época escolhida em A)", META,
        lambda epoca: bm25(texto("meta"), G["Q"], 4., .6, razao=G["pesos"][epoca]), [dict(epoca=e) for e in (1, 2, 3)])
    add("B5", B, "+ popularidade recente", "B1", "score × (1 + alfa·ln(1 + reviews dos últimos dias))", META,
        lambda dias, alfa: bm25(texto("meta"), G["Q"], 4., .6, mult=fator_pop(dias, alfa)), pops)
    add("B6", B, "+ 10 reviews (T15b)", "B1", "texto do jogo", R10, lambda: bm25(texto("meta", "r10"), G["Q"], 4., .6))
    def concat(c):
        return lambda k1, b: bm25(texto("meta", c), G["Q"], k1, b)
    def separado(c):
        def f(k1, w, br):
            TT = (por_tamanho(texto("meta"), .6) + w * por_tamanho(G["X"][c], br)).tocsr()
            TT.sort_indices()
            return bm25(texto("meta", c), G["Q"], k1, None, T=TT)
        return f
    add("B7", B, "+ 10 reviews, reajustado", "B6", "`k1` e `b`", R10, concat("r10"), k1b)
    add("B8", B, "+ 10 reviews em campo separado", "B7", "BM25F: reviews com peso e normalização próprios", R10, separado("r10"), campos)
    add("B9", B, "+ as reviews da F, reajustado", "B7", "texto do jogo: mesma informação que a F viu", R50, concat("r50"), k1b)
    add("B10", B, "+ todas, sem reajuste", "B6", "texto do jogo", TODAS, lambda: bm25(texto("meta", "todas"), G["Q"], 4., .6))
    add("B11", B, "+ todas, reajustado", "B10", "`k1` e `b`", TODAS, concat("todas"), k1b)
    add("B12", B, "+ todas nota 4-5, reajustado", "B11", "tira as reviews de nota 1 a 3", POS, concat("pos"), k1b)
    add("B13", B, "+ todas em campo separado", "B11", "BM25F", TODAS, separado("todas"), campos)
    add("B14", B, "+ todas + peso aprendido", "B11", "pesos por palavra da B4", TODAS,
        lambda epoca: bm25(texto("meta", "todas"), G["Q"], **escolhido("B11"), razao=G["pesos"][epoca]), [dict(epoca=e) for e in (1, 2, 3)])
    add("B15", B, "+ todas + popularidade", "B11", "popularidade recente", TODAS,
        lambda dias, alfa: bm25(texto("meta", "todas"), G["Q"], **escolhido("B11"), mult=fator_pop(dias, alfa)), pops)
    add("B16", B, "+ todas + peso aprendido + popularidade", "B15", "pesos por palavra da B4", TODAS,
        lambda dias, alfa: bm25(texto("meta", "todas"), G["Q"], **escolhido("B11"), mult=fator_pop(dias, alfa),
                                razao=G["pesos"][escolhido("B4")["epoca"]]), pops)

    add("B17", B, "+ 10 reviews + peso aprendido", "B6", "pesos por palavra da B4 (02/12)", R10,
        lambda epoca: bm25(texto("meta", "r10"), G["Q"], 4., .6, razao=G["pesos"][epoca]), [dict(epoca=e) for e in (1, 2, 3)])

    # --- neural
    N = "BGE-M3"
    densos = [dict(dias=d, alfa=a) for d in (30, 90, 365) for a in (.0025, .005, .01, .02, .04)]
    add("N0", N, "base", None, "sem ajuste", META, lambda: denso(["bge"]))
    add("N1", N, "base + 10 reviews", "N0", "texto do jogo", R10, lambda: denso(["bge_reviews"]))
    add("N2", N, "base + popularidade", "N0", "cosseno + alfa·ln(1 + reviews dos últimos dias)", META,
        lambda dias, alfa: denso(["bge"], dias=dias, alfa=alfa), densos)
    F = "BGE-M3 ajustado"
    for nome, pai, muda in (("A", "N0", "144.258 pares (até 10 por jogo), 1 época, lr 1e-5, lote 256, escala 20, negativos só do lote"),
                            ("T1", "A", "escala da perda 20 → 50"), ("T3", "T1", "só pares sem ruído (109.877)"),
                            ("T2", "T1", "+ 3 negativos difíceis minerados pela A"), ("T4", "T2", "lr 1e-5 → 2e-5"),
                            ("T5", "T4", "lote 256 → 1.024"), ("T6", "T4", "1 → 2 épocas"),
                            ("F", "T6", "até 50 reviews por jogo (301.799 pares)"),
                            ("F2", "F", "+1 época, lr 1e-5, negativos minerados pela F")):
        add(f"FT-{nome}", F, f"rodada {nome}", pai if pai == "N0" else f"FT-{pai}", muda, META, lambda n=nome: topo_do_treino(n))
    add("N3", F, "F, jogo com 10 reviews", "FT-F", "texto do jogo na indexação", R10, lambda: denso(["bge_ft_reviews"]))
    add("N4", F, "F, jogo com 10 reviews, 4.096 tokens", "N3", "limite de 2.048 → 4.096 tokens", R10, lambda: denso(["bge_ft_reviews_4096"]))
    add("N5", F, "F2, jogo com 10 reviews", "FT-F2", "texto do jogo na indexação", R10, lambda: denso(["bge_ft2_reviews"]))
    add("N6", F, "F2 + popularidade", "FT-F2", "cosseno + alfa·ln(1 + reviews dos últimos dias)", META,
        lambda dias, alfa: denso(["bge_ft2"], dias=dias, alfa=alfa), densos)
    add("N7", F, "F2 com reviews + popularidade", "N5", "cosseno + alfa·ln(1 + reviews dos últimos dias)", R10,
        lambda dias, alfa: denso(["bge_ft2_reviews"], dias=dias, alfa=alfa), densos)
    add("N8", F, "F2, média dos dois vetores", "FT-F2", "w·cosseno com reviews + (1-w)·cosseno sem reviews", "os dois textos",
        lambda w: denso(["bge_ft2", "bge_ft2_reviews"], (1 - w, w)), [dict(w=w) for w in (.25, .5, .75)])
    if (ART / "vetores" / "bge_ft2rev_reviews_info.json").exists():
        add("N9", F, "F2_rev, jogo com 10 reviews", "N5", "+1 época com reviews no texto do jogo", R10, lambda: denso(["bge_ft2rev_reviews"]))
    if (ART / "vetores" / "bge_ft2rev_info.json").exists():
        add("N10", F, "F2_rev, só metadados", "FT-F2", "+1 época com reviews no texto do jogo (indexa só metadados)", META,
            lambda: denso(["bge_ft2rev"]))

    # --- fusões
    H = "Fusão (RRF)"
    rr = [dict(c=c, w=w) for c in (5, 10, 30, 60, 100) for w in (.1, .25, .5, 1.)]
    rg = [dict(c=c, w=w) for c in (5, 10, 30, 60, 100) for w in (.25, .5, 1., 2.)]
    for id, nome, pai, ids, g in (("H1", "BM25 oficial + BGE-M3 base", "B1", ("B1", "N0"), rg),
                                  ("H2", "BM25 + 10 reviews + BGE-M3 base", "B6", ("B6", "N0"), rg),
                                  ("H3", "F2 + BM25 oficial", "FT-F2", ("FT-F2", "B1"), rr),
                                  ("H4", "F2 + BM25 com todas as reviews", "FT-F2", ("FT-F2", "B11"), rr),
                                  ("H5", "F2 + BM25 com todas + popularidade", "FT-F2", ("FT-F2", "B15"), rr),
                                  ("H6", "F2 + F2 com 10 reviews", "FT-F2", ("FT-F2", "N5"), rr),
                                  ("H7", "F2 + F2 com 10 reviews + BM25 com todas", "H6", ("FT-F2", "N5", "B11"), rr),
                                  ("H8", "F2 com popularidade + BM25 com todas + popularidade", "N6", ("N6", "B15"), rr)):
        add(id, H, nome, pai, "junta as posições de " + " + ".join(ids), "o de cada método", lambda c, w, ids=ids: fusao(ids, c, w), g)

    # --- grade completa de híbridos (02/12): cada BM25 × cada modelo neural; o neural tem peso 1, o BM25 peso w
    HX = "Fusão (grade BM25 × neural)"
    lexicos = {"B1": "BM25 oficial", "B6": "BM25 + 10 reviews", "B4": "BM25 ajustado", "B17": "BM25 ajustado + 10 reviews"}
    neurais = {"N0": "base", "N1": "base + reviews", "FT-F2": "F2", "N5": "F2 + reviews", "N10": "F2_rev", "N9": "F2_rev + reviews"}
    feitos = {r["id"] for r in R}
    gx = [dict(c=c, w=w) for c in (5, 10, 30, 60, 100) for w in (.1, .25, .5, 1., 2.)]
    for n, nn in neurais.items():
        for l, ll in lexicos.items():
            if n in feitos and l in feitos:
                add(f"HX-{l}-{n}", HX, f"{nn} + {ll}", n, f"junta as posições de {n} + {l}", "o de cada método",
                    lambda c, w, ids=(n, l): fusao(ids, c, w), gx)
    return R


def escolhido(id: str) -> dict:
    return json.loads((DIR / "topos" / f"{id}.json").read_text())["escolhido"]


# ------------------------------------------------------------------ execução
def medir(t: np.ndarray) -> dict:
    h = t == G["alvo"][:, None]
    p = np.where(h.any(1), h.argmax(1) + 1, 0)
    r, n = (p > 0).astype(float), np.where((p > 0) & (p <= 10), 1 / np.log2(np.maximum(p, 1) + 1), 0.0)
    A, nv = G["A"], G["novo"]
    return dict(A_recall100=r[A].mean(), A_ndcg10=n[A].mean(), B_recall100=r[~A].mean(), B_ndcg10=n[~A].mean(),
                val_recall100=r.mean(), val_ndcg10=n.mean(), novo_recall100=r[nv].mean(), conhecido_recall100=r[~nv].mean())


def _cand(i):
    fn, grade = G["job"]
    t = fn(**grade[i])
    return i, medir(t), t


def executar(r: dict, procs: int) -> None:
    t0 = time.time()
    G["job"] = (r["fn"], r["grade"])
    with ProcessPoolExecutor(min(procs, len(r["grade"])), mp_context=mp.get_context("fork")) as ex:
        saidas = list(ex.map(_cand, range(len(r["grade"]))))
    i, m, t = max(saidas, key=lambda s: (s[1]["A_recall100"], s[1]["A_ndcg10"]))
    esc = r["grade"][i]
    borda = sorted(k for k in esc if len({g[k] for g in r["grade"]}) > 2
                   and esc[k] in (min(g[k] for g in r["grade"]), max(g[k] for g in r["grade"])))
    np.save(DIR / "topos" / f"{r['id']}.npy", t)
    (DIR / "topos" / f"{r['id']}.json").write_text(json.dumps(
        {"id": r["id"], "escolhido": esc, "n_combinacoes": len(r["grade"]), "na_borda": borda, "medida": m,
         "grade": [{**r["grade"][j], **mm} for j, mm, _ in saidas], "tempo_s": round(time.time() - t0, 1)}, default=float))
    print(f"{r['id']:6} {m['val_recall100']:.4f} / {m['val_ndcg10']:.4f}  novo {m['novo_recall100']:.3f} conhecido "
          f"{m['conhecido_recall100']:.3f}  {esc} borda={borda}  {time.time() - t0:.0f}s  | {r['nome']}", flush=True)


def _metr(id):
    res = em_resultados(ler_topo(id))
    met = avaliar_metodo(id, "val", G["cat"], G["val"], G["popu"], res, indice_tfidf=G["ind"], novidade_por_item=G["nov"])
    return met, _series_por_consulta(G["cons_ord"], res, met)


def consolidar(R: list[dict], procs: int) -> None:
    G["popu"] = pd.read_parquet(ART / "popularidade.parquet")
    G["ind"] = IndiceDiversidadeTFIDF.a_partir_do_catalogo(G["cat"])
    G["nov"] = calcular_novidade_por_item(G["cat"], G["popu"])
    G["cons_ord"] = G["val"].sort_values("query_id", kind="mergesort").reset_index(drop=True)
    R = [r for r in R if (DIR / "topos" / f"{r['id']}.npy").exists()]
    with ProcessPoolExecutor(procs, mp_context=mp.get_context("fork")) as ex:
        saidas = dict(zip([r["id"] for r in R], ex.map(_metr, [r["id"] for r in R])))
    pd.concat([m for m, _ in saidas.values()]).to_csv(DIR / "metricas.csv", index=False)
    series = {k: s for k, (_, s) in saidas.items()}
    novo = G["cons_ord"]["item_novo"].to_numpy()
    nomes = [f"{m}@{k}" for m, k in METRICAS]
    linhas, grades = [], []
    for r in R:
        info = json.loads((DIR / "topos" / f"{r['id']}.json").read_text())
        s, met = series[r["id"]], saidas[r["id"]][0]
        v = met[met["segmento"] == "todos"].set_index(["metrica", "k"])["valor"]
        lin = {k: r[k] for k in ("id", "familia", "nome", "pai", "muda", "texto_jogo")}
        lin |= {"escolhido": json.dumps(info["escolhido"]), "n_combinacoes": info["n_combinacoes"], "na_borda": ",".join(info["na_borda"])}
        lin |= {n: s[:, i].mean() for i, n in enumerate(nomes)}
        lin |= {f"{n}_novo": s[novo, i].mean() for i, n in enumerate(nomes)}
        lin |= {f"{n}_conhecido": s[~novo, i].mean() for i, n in enumerate(nomes)}
        lin |= {f"{n}_proj_teste": FRAC_NOVO_TESTE * lin[f"{n}_novo"] + (1 - FRAC_NOVO_TESTE) * lin[f"{n}_conhecido"] for n in nomes}
        lin |= {f"{m}@10": v[(m, 10)] for m in ("cobertura", "diversidade", "novidade")}
        lin |= {"A_recall@100": info["medida"]["A_recall100"], "B_recall@100": info["medida"]["B_recall100"]}
        for rot, ref in (("pai", r["pai"]), ("F2", "FT-F2")):
            if ref in series:
                d, inf, sup = _bootstrap_pareado(s, series[ref], 1000, 42)
                for i, n in enumerate(nomes):
                    lin |= {f"dif_{rot}_{n}": d[i], f"dif_{rot}_{n}_inf": inf[i], f"dif_{rot}_{n}_sup": sup[i]}
        linhas.append(lin)
        grades += [{"id": r["id"], **g} for g in info["grade"]]
    pd.DataFrame(linhas).to_csv(DIR / "rodadas.csv", index=False)
    pd.DataFrame(grades).to_csv(DIR / "grades.csv", index=False)
    print(f"consolidado: {len(linhas)} rodadas, {len(grades)} combinações -> {DIR}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", nargs="*", default=None, help="roda só estes IDs (as dependências precisam existir)")
    ap.add_argument("--refazer", nargs="*", default=[])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--split", choices=("val", "test"), default="val",
                    help="test: só aplica os parâmetros escolhidos na validação e grava o top 100 (sem métricas)")
    a = ap.parse_args(argv)
    if a.split == "test":
        return main_teste(a)
    (DIR / "topos").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    preparar()
    print(f"dados prontos em {time.time() - t0:.0f}s; reviews: {G['n_reviews']}", flush=True)
    R = montar_rodadas()
    if any(r["id"] in ("B4", "B14", "B16") for r in R):
        G["pesos"] = aprender_pesos()
    for r in R:
        feito = (DIR / "topos" / f"{r['id']}.json").exists()      # o .json é gravado por último
        if (a.so is None or r["id"] in a.so) and (not feito or r["id"] in a.refazer):
            try:
                executar(r, a.procs)
            except Exception as e:  # noqa: BLE001 - uma rodada com erro não impede as outras
                print(f"{r['id']} FALHOU: {e!r}", flush=True)
    consolidar(R, a.procs)
    return 0


TESTE_PADRAO = ("P0", "P5", "B1", "B4", "B6", "B11", "B14", "B15", "B16", "B17", "N0", "N1", "N2", "FT-F2", "N5", "N6",
                "N7", "N8", "N9", "N10", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")


def main_teste(a) -> int:
    """Teste: cada rodada com os parâmetros já escolhidos na validação; grava só o top 100 (nenhuma métrica)."""
    global SPLIT
    SPLIT = "test"
    pasta_topos().mkdir(parents=True, exist_ok=True)
    preparar()
    R = montar_rodadas()
    G["pesos"] = aprender_pesos()                        # já gravados: só lê
    alvo = set(a.so) if a.so else set(TESTE_PADRAO) | {r["id"] for r in R if r["id"].startswith("HX-")}
    for r in R:
        if r["id"] not in alvo:
            continue
        arq = pasta_topos() / f"{r['id']}.npy"
        if arq.exists() and r["id"] not in a.refazer:
            continue
        try:
            esc = escolhido(r["id"])
            t0 = time.time()
            np.save(arq, r["fn"](**esc))
            (pasta_topos() / f"{r['id']}.json").write_text(json.dumps({"id": r["id"], "escolhido_na_val": esc, "split": SPLIT}))
            print(f"[teste] {r['id']:12} {esc}  {time.time() - t0:.0f}s | {r['nome']}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[teste] {r['id']} FALHOU: {e!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
