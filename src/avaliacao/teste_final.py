"""Teste final (T11): métricas oficiais dos métodos fixados ANTES de ler o teste, numa única execução.

Lista travada em 02/12 (D8 aprovada pela dupla; E1 = H7; reranker fora pela D7), em ``docs/notas/I02-plano-execucao.md``.
Os top 100 do teste foram gravados por ``python -m src.avaliacao.variacoes --split test`` com os parâmetros
escolhidos na validação (nenhuma métrica calculada ali); o TF-IDF usa o resultado oficial da T02.

Uso (uma vez só):
    python -m src.avaliacao.teste_final --confirmar

Grava em ``artefatos/teste/``: ``metricas_teste.csv`` (esquema ``metricas``, todos os segmentos e K),
``resumo_teste.csv`` (uma linha por método, com diferença pareada contra a F2 e contra o BM25), ``conferencias.json``
e ``RODADO.json`` (trava contra uma segunda execução).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from src import config
from src.avaliacao.com_reviews import METRICAS, _bootstrap_pareado, _series_por_consulta
from src.avaliacao.metricas import IndiceDiversidadeTFIDF, avaliar_metodo, calcular_novidade_por_item

ART = config.ARTEFATOS
SAIDA = ART / "teste"
TOPOS = ART / "variacoes" / "topos_test"

# (id, rótulo, origem): "topo" = artefatos/variacoes/topos_test/<id>.npy; senão, arquivo de resultados oficial
LISTA: tuple[tuple[str, str, str], ...] = (
    ("P0", "Popularidade", "topo"),
    ("T0", "TF-IDF", "resultados/tfidf_test.parquet"),
    ("B1", "BM25", "topo"),
    ("B6", "BM25 + 10 reviews", "topo"),
    ("B4", "BM25 ajustado", "topo"),
    ("B17", "BM25 ajustado + 10 reviews", "topo"),
    ("B11", "BM25 + todas as reviews (reforçado)", "topo"),
    ("N0", "BGE-M3 base", "topo"),
    ("N1", "BGE-M3 base + 10 reviews", "topo"),
    ("FT-F2", "BGE-M3 ajustado (F2)", "topo"),
    ("N5", "F2 + 10 reviews", "topo"),
    ("H7", "Híbrido: F2 + F2 com reviews + BM25 com todas", "topo"),
    ("H8", "Híbrido com popularidade: F2 + BM25 com todas", "topo"),
)
# conferência: o topo da I03 deve reproduzir o resultado oficial/exportado (mesmo método, outro código)
CONFERIR = {"B1": "resultados/bm25_test.parquet", "N0": "resultados/bge_test.parquet",
            "FT-F2": "resultados/bge_ft2_test.parquet", "N5": "resultados/bge_ft2_reviews_test.parquet"}
G: dict = {}


def resultados_de_topo(rid: str, qids: np.ndarray, asins: np.ndarray) -> pd.DataFrame:
    t = np.load(TOPOS / f"{rid}.npy")
    assert t.shape[0] == len(qids), f"{rid}: {t.shape[0]} linhas para {len(qids)} consultas"
    df = pd.DataFrame({"query_id": np.repeat(qids, t.shape[1]), "i": t.ravel(),
                       "posicao": np.tile(np.arange(1, t.shape[1] + 1, dtype=np.int64), len(qids))})
    df = df[df["i"] >= 0]
    df.insert(1, "parent_asin", asins[df.pop("i").to_numpy()])
    df["score"] = (101 - df["posicao"]).astype(float)
    return df.reset_index(drop=True)


def _avaliar(item):
    rid, rotulo, res = item
    met = avaliar_metodo(rid, "test", G["cat"], G["cons"], G["popu"], res,
                         indice_tfidf=G["ind"], novidade_por_item=G["nov"])
    return rid, met, _series_por_consulta(G["cons_ord"], res, met)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirmar", action="store_true", help="obrigatório: o teste só pode ser lido uma vez")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(argv)
    SAIDA.mkdir(parents=True, exist_ok=True)
    if (SAIDA / "RODADO.json").exists():
        raise SystemExit(f"O teste já foi rodado: {(SAIDA / 'RODADO.json').read_text()}")
    if not a.confirmar:
        raise SystemExit("Passe --confirmar: o teste é lido uma única vez, com a lista travada.")

    t0 = time.time()
    cat = pd.read_parquet(ART / "catalogo.parquet").sort_values("parent_asin").reset_index(drop=True)
    asins = cat["parent_asin"].astype(str).to_numpy()
    cons = pd.read_parquet(ART / "consultas_test.parquet")
    qids = cons.sort_values(["timestamp", "query_id"])["query_id"].astype(str).to_numpy()   # ordem dos topos
    popu = pd.read_parquet(ART / "popularidade.parquet")

    resultados, conferencias = {}, {}
    for rid, rotulo, origem in LISTA:
        if origem == "topo":
            res = resultados_de_topo(rid, qids, asins)
        else:
            res = pd.read_parquet(ART / origem)
        resultados[rid] = (rotulo, res.astype({"query_id": str, "parent_asin": str}))
    for rid, arq in CONFERIR.items():                 # só compara listas; não usa o jogo certo
        if (ART / arq).exists():
            a_ = resultados[rid][1].query("posicao <= 10")[["query_id", "parent_asin"]]
            b_ = pd.read_parquet(ART / arq).query("posicao <= 10")[["query_id", "parent_asin"]].astype(str)
            conferencias[rid] = {"arquivo": arq, "top10_em_comum": round(len(a_.merge(b_)) / max(len(b_), 1), 4)}
    print("conferências:", json.dumps(conferencias, ensure_ascii=False), flush=True)

    G.update(cat=cat, cons=cons, popu=popu, ind=IndiceDiversidadeTFIDF.a_partir_do_catalogo(cat),
             nov=calcular_novidade_por_item(cat, popu),
             cons_ord=cons.sort_values("query_id", kind="mergesort").reset_index(drop=True))
    itens = [(rid, rot, res) for rid, (rot, res) in resultados.items()]
    with ProcessPoolExecutor(min(a.procs, len(itens)), mp_context=mp.get_context("fork")) as ex:
        saidas = {rid: (met, s) for rid, met, s in ex.map(_avaliar, itens)}

    pd.concat([m for m, _ in saidas.values()]).to_csv(SAIDA / "metricas_teste.csv", index=False)
    novo = G["cons_ord"]["item_novo"].to_numpy(bool)
    nomes = [f"{m}@{k}" for m, k in METRICAS]
    linhas = []
    for rid, rotulo, _ in LISTA:
        met, s = saidas[rid]
        lin = {"id": rid, "metodo": rotulo}
        lin |= {n: s[:, i].mean() for i, n in enumerate(nomes)}
        lin |= {f"{n}_novo": s[novo, i].mean() for i, n in enumerate(nomes)}
        lin |= {f"{n}_conhecido": s[~novo, i].mean() for i, n in enumerate(nomes)}
        todos = met[met["segmento"] == "todos"].set_index(["metrica", "k"])["valor"]
        lin |= {f"{m}@10": todos.get((m, 10), np.nan) for m in ("cobertura", "diversidade", "novidade")}
        for ref in ("FT-F2", "B1"):
            if ref != rid:
                d, inf, sup = _bootstrap_pareado(s, saidas[ref][1], 1000, 42)
                for i, n in enumerate(nomes):
                    lin |= {f"dif_{ref}_{n}": d[i], f"dif_{ref}_{n}_inf": inf[i], f"dif_{ref}_{n}_sup": sup[i]}
        linhas.append(lin)
    resumo = pd.DataFrame(linhas)
    resumo.to_csv(SAIDA / "resumo_teste.csv", index=False)
    (SAIDA / "conferencias.json").write_text(json.dumps(conferencias, indent=2, ensure_ascii=False))
    (SAIDA / "RODADO.json").write_text(json.dumps({
        "quando": datetime.now().isoformat(timespec="seconds"), "n_consultas": len(cons), "n_novos": int(novo.sum()),
        "metodos": [r for r, _, _ in LISTA], "tempo_s": round(time.time() - t0, 1)}, ensure_ascii=False))
    pd.set_option("display.width", 220)
    print(resumo[["id", "metodo", "recall@100", "ndcg@10", "recall@100_novo", "recall@100_conhecido"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
