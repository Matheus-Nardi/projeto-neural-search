"""Motor de busca baseline por popularidade no conjunto de treino (T02).

Ignora o texto da consulta e devolve sempre os jogos mais avaliados no treino,
em ordem decrescente de ``n_treino`` com desempate determinístico por
``parent_asin`` crescente.
"""

from __future__ import annotations

import time
from pathlib import Path

from src.busca._comum import resolver_dir_artefatos
from src.contratos import REGISTRO, Resultado, validar_parquet

NOME_MOTOR: str = "popularidade"

# Cache em memória por diretório de artefatos para carregar o índice uma única vez
_CACHE: dict[Path, BuscadorPopularidade] = {}


class BuscadorPopularidade:
    """Devolve o mesmo ranking fixo de popularidade (treino) para toda consulta."""

    nome: str = NOME_MOTOR

    def __init__(self, dir_artefatos: Path | None = None) -> None:
        t0 = time.perf_counter()
        self.dir_artefatos: Path = resolver_dir_artefatos(dir_artefatos)

        pop = validar_parquet(self.dir_artefatos / "popularidade.parquet", "popularidade")
        pop = pop.sort_values(
            by=["n_treino", "parent_asin"],
            ascending=[False, True],
            kind="mergesort",
        ).reset_index(drop=True)

        ranking: list[Resultado] = []
        vistos: set[str] = set()
        for pos, linha in enumerate(pop.itertuples(index=False), start=1):
            asin = str(linha.parent_asin)
            vistos.add(asin)
            ranking.append(
                Resultado(
                    parent_asin=asin,
                    posicao=pos,
                    score=float(linha.n_treino),
                )
            )

        # Se o catálogo existir e tiver jogos sem review no treino, inclui ao final
        # com score 0.0 (útil quando k excede len(popularidade), ex.: fixtures pequenos).
        caminho_catalogo = self.dir_artefatos / "catalogo.parquet"
        if caminho_catalogo.exists():
            catalogo = validar_parquet(caminho_catalogo, "catalogo")
            restantes = sorted(
                asin
                for asin in catalogo["parent_asin"].astype(str).tolist()
                if asin not in vistos
            )
            pos_inicial = len(ranking) + 1
            for pos, asin in enumerate(restantes, start=pos_inicial):
                ranking.append(Resultado(parent_asin=asin, posicao=pos, score=0.0))

        self._ranking: tuple[Resultado, ...] = tuple(ranking)
        self.tempo_construcao_s: float = time.perf_counter() - t0

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        """Retorna os ``k`` jogos mais populares do treino (ignora ``consulta``)."""
        if k <= 0:
            return []
        return list(self._ranking[:k])


def registrar(dir_artefatos: Path | None = None) -> None:
    """Carrega o ranking de popularidade uma única vez e registra em ``REGISTRO``."""
    pasta = resolver_dir_artefatos(dir_artefatos)
    if NOME_MOTOR in REGISTRO:
        atual = REGISTRO.obter(NOME_MOTOR)
        if getattr(atual, "dir_artefatos", None) == pasta:
            return

    buscador = _CACHE.get(pasta)
    if buscador is None:
        buscador = BuscadorPopularidade(pasta)
        _CACHE[pasta] = buscador

    REGISTRO.registrar(buscador, substituir=True)
