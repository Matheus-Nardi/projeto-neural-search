"""Carrega os vetores do catálogo numa coleção do Qdrant (I01).

Uso: python -m src.neural.indexar                  # coleção bgem3_catalogo (I01)
     python -m src.neural.indexar --nome bge_ft2    # coleção bge_ft2_catalogo (modelo ajustado, 02/12)

- Distância cosseno (os vetores já têm norma 1, então score = produto interno).
- ID do ponto = linha da matriz ``bgem3_catalogo.npy``; payload = ``parent_asin``.
- O Qdrant constrói um índice HNSW (m=16, ef_construct=100, padrão) para a demo.
  A avaliação NÃO usa esse índice: ``gerar_resultados`` pede busca exata.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src import config
from src.neural.modelo import DIMENSAO, NOME_MODELO
from src.neural.qdrant import conectar


def main(argv: list[str] | None = None) -> int:
    from qdrant_client import models

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nome", default=NOME_MODELO, help="prefixo dos vetores em artefatos/vetores (ex.: bge_ft2)")
    a = ap.parse_args(argv)
    COLECAO = f"{a.nome}_catalogo"
    pasta = config.obter_artefatos() / "vetores"
    vetores = np.load(pasta / f"{a.nome}_catalogo.npy")
    asins = pd.read_parquet(pasta / f"{a.nome}_catalogo_ids.parquet")["id"].tolist()
    assert vetores.shape == (len(asins), DIMENSAO), vetores.shape

    cliente = conectar()
    if cliente.collection_exists(COLECAO):
        cliente.delete_collection(COLECAO)
    cliente.create_collection(
        COLECAO,
        vectors_config=models.VectorParams(size=DIMENSAO, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
    )

    inicio = time.perf_counter()
    cliente.upload_collection(
        COLECAO,
        vectors=vetores,
        payload=({"parent_asin": a} for a in asins),
        ids=range(len(asins)),
        batch_size=512,
        wait=True,
    )
    # Espera o HNSW terminar de ser construído (status "green").
    while cliente.get_collection(COLECAO).status != models.CollectionStatus.GREEN:
        time.sleep(1)
    tempo = time.perf_counter() - inicio

    n = cliente.count(COLECAO, exact=True).count
    print(f"Coleção {COLECAO}: {n} pontos, carga + HNSW em {tempo:.1f}s")
    assert n == len(asins)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
