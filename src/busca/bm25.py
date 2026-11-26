"""Motor de busca léxica por BM25 usando ``bm25s`` (T02).

Indexa o campo ``texto`` de ``catalogo.parquet`` e ordena os candidatos por
score BM25 decrescente, com desempate determinístico por ``parent_asin``
crescente.
"""

from __future__ import annotations

import time
from pathlib import Path

import bm25s

from src.busca._comum import (
    carregar_catalogo_ordenado,
    resolver_dir_artefatos,
    selecionar_top_k,
)
from src.contratos import REGISTRO, Resultado

NOME_MOTOR: str = "bm25"

# Parâmetros padrão fixados na validação (grade em consultas_val.parquet)
K1_PADRAO: float = 1.5
B_PADRAO: float = 0.75
METHOD_PADRAO: str = "lucene"
STOPWORDS_PADRAO: str = "en"

# Cache em memória por diretório de artefatos para carregar o índice uma única vez
_CACHE: dict[Path, BuscadorBM25] = {}


class BuscadorBM25:
    """Busca jogos por relevância lexical BM25 sobre os textos do catálogo."""

    nome: str = NOME_MOTOR

    def __init__(
        self,
        dir_artefatos: Path | None = None,
        *,
        k1: float = K1_PADRAO,
        b: float = B_PADRAO,
        method: str = METHOD_PADRAO,
        stopwords: str | list[str] | None = STOPWORDS_PADRAO,
    ) -> None:
        t0 = time.perf_counter()
        self.dir_artefatos: Path = resolver_dir_artefatos(dir_artefatos)
        self.k1: float = k1
        self.b: float = b
        self.method: str = method
        self.stopwords: str | list[str] | None = stopwords

        catalogo = carregar_catalogo_ordenado(self.dir_artefatos)
        self._asins: tuple[str, ...] = tuple(catalogo["parent_asin"].astype(str).tolist())
        textos = catalogo["texto"].fillna("").astype(str).tolist()

        if textos and any(t.strip() for t in textos):
            tokens_corpus = bm25s.tokenize(
                textos,
                stopwords=stopwords,
                show_progress=False,
            )
            self._indice = bm25s.BM25(
                k1=k1,
                b=b,
                method=method,
                dtype="float32",
            )
            self._indice.index(tokens_corpus, show_progress=False)
            self._vazio = False
        else:
            self._indice = None
            self._vazio = True

        self.tempo_construcao_s: float = time.perf_counter() - t0

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        """Retorna até ``k`` jogos ordenados por score BM25 decrescente."""
        if k <= 0 or self._vazio or not consulta or not consulta.strip():
            return []

        tokens = bm25s.tokenize(
            [consulta],
            stopwords=self.stopwords,
            return_ids=False,
            show_progress=False,
        )[0]
        if not tokens:
            return []

        scores = self._indice.get_scores(tokens)
        return selecionar_top_k(scores, self._asins, k)


def registrar(dir_artefatos: Path | None = None) -> None:
    """Carrega o índice BM25 uma única vez e registra em ``REGISTRO``."""
    pasta = resolver_dir_artefatos(dir_artefatos)
    if NOME_MOTOR in REGISTRO:
        atual = REGISTRO.obter(NOME_MOTOR)
        if getattr(atual, "dir_artefatos", None) == pasta:
            return

    buscador = _CACHE.get(pasta)
    if buscador is None:
        buscador = BuscadorBM25(pasta)
        _CACHE[pasta] = buscador

    REGISTRO.registrar(buscador, substituir=True)
