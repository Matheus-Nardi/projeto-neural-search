"""Gera o top 100 do neural consultando o Qdrant com busca EXATA (I01).

Uso:
    python -m src.neural.gerar_resultados --split val test val_sem_cola

Por que exata: o Recall@K deve medir o modelo, não a perda do índice
aproximado. A comparação exata x ANN é feita à parte (T05).

Saída:
    artefatos/resultados/bgem3_{val,test}.parquet
    artefatos/sem_cola/resultados/bgem3_val_sem_cola.parquet

Conferência: refaz o top 100 com numpy (produto interno) e compara com o Qdrant.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import config
from src.contratos import validar_dataframe
from src.neural.modelo import NOME_MODELO
from src.neural.qdrant import COLECAO, conectar

K = config.TOP_K_PADRAO
LOTE = 64


def buscar_qdrant(vetores: np.ndarray, exata: bool = True) -> tuple[list[list], float]:
    """Top K de cada vetor no Qdrant. Devolve [(id_ponto, score)...] e o tempo total."""
    from qdrant_client import models

    cliente = conectar()
    params = models.SearchParams(exact=exata)
    saida: list[list] = []
    inicio = time.perf_counter()
    for i in range(0, len(vetores), LOTE):
        pedidos = [
            models.QueryRequest(query=v.tolist(), limit=K, params=params, with_payload=False)
            for v in vetores[i : i + LOTE]
        ]
        for resp in cliente.query_batch_points(COLECAO, requests=pedidos):
            saida.append([(p.id, p.score) for p in resp.points])
    return saida, time.perf_counter() - inicio


def conferir_com_numpy(vetores: np.ndarray, catalogo: np.ndarray, qdrant: list[list]) -> dict:
    """Compara o top 10 e o top 100 do Qdrant com a busca exata em numpy."""
    iguais10 = iguais100 = 0
    for i in range(0, len(vetores), 1024):
        scores = vetores[i : i + 1024] @ catalogo.T
        top = np.argpartition(-scores, K, axis=1)[:, :K]
        for j, linha in enumerate(top):
            ordem = linha[np.argsort(-scores[j, linha])]
            ids_q = [pid for pid, _ in qdrant[i + j]]
            iguais10 += set(ordem[:10]) == set(ids_q[:10])
            iguais100 += set(ordem) == set(ids_q)
    n = len(vetores)
    return {"top10_igual": iguais10 / n, "top100_igual": iguais100 / n}


def gerar(split: str) -> None:
    art = config.obter_artefatos()
    pasta_vet = art / "vetores"
    catalogo = np.load(pasta_vet / f"{NOME_MODELO}_catalogo.npy")
    asins = pd.read_parquet(pasta_vet / f"{NOME_MODELO}_catalogo_ids.parquet")["id"].tolist()
    vetores = np.load(pasta_vet / f"{NOME_MODELO}_{split}.npy")
    qids = pd.read_parquet(pasta_vet / f"{NOME_MODELO}_{split}_ids.parquet")["id"].tolist()

    res, tempo = buscar_qdrant(vetores, exata=True)

    linhas = [
        (qid, asins[pid], pos, float(score))
        for qid, lista in zip(qids, res, strict=True)
        for pos, (pid, score) in enumerate(lista, start=1)
    ]
    df = pd.DataFrame(linhas, columns=["query_id", "parent_asin", "posicao", "score"])
    df["posicao"] = df["posicao"].astype("int64")
    validar_dataframe(df, "resultados")
    assert df["query_id"].nunique() == len(qids), "consulta sem resultado"

    if split == "val_sem_cola":
        destino = art / "sem_cola" / "resultados" / f"{NOME_MODELO}_val_sem_cola.parquet"
    else:
        destino = art / "resultados" / f"{NOME_MODELO}_{split}.parquet"
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(destino, index=False)

    conf = conferir_com_numpy(vetores, catalogo, res)
    print(
        f"[{split}] {len(qids)} consultas, {len(df)} linhas, busca exata no Qdrant "
        f"{tempo:.1f}s ({tempo / len(qids) * 1000:.2f} ms/consulta, lotes de {LOTE}); "
        f"igual ao numpy: top10={conf['top10_igual']:.4f} top100={conf['top100_igual']:.4f} "
        f"-> {destino}"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Top 100 do neural via Qdrant (busca exata).")
    p.add_argument("--split", nargs="+", choices=["val", "test", "val_sem_cola"],
                   default=["val", "test", "val_sem_cola"])
    for split in p.parse_args(argv).split:
        gerar(split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
