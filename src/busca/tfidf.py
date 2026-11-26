"""Motor de busca léxica por TF-IDF com similaridade de cosseno (T02).

Indexa o campo ``texto`` de ``catalogo.parquet`` com ``TfidfVectorizer`` e
ordena os candidatos por similaridade de cosseno decrescente, com desempate
determinístico por ``parent_asin`` crescente.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.busca._comum import (
    carregar_catalogo_ordenado,
    resolver_dir_artefatos,
    selecionar_top_k,
)
from src.contratos import REGISTRO, Resultado

NOME_MOTOR: str = "tfidf"

# Parâmetros padrão fixados na validação (grade em consultas_val.parquet)
SUBLINEAR_TF_PADRAO: bool = False
NGRAM_RANGE_PADRAO: tuple[int, int] = (1, 2)
MIN_DF_PADRAO: int = 2
STOP_WORDS_PADRAO: str | None = "english"

# Cache em memória por diretório de artefatos para carregar o índice uma única vez
_CACHE: dict[Path, BuscadorTFIDF] = {}


class BuscadorTFIDF:
    """Busca jogos por similaridade de cosseno sobre vetores TF-IDF do catálogo."""

    nome: str = NOME_MOTOR

    def __init__(
        self,
        dir_artefatos: Path | None = None,
        *,
        sublinear_tf: bool = SUBLINEAR_TF_PADRAO,
        ngram_range: tuple[int, int] = NGRAM_RANGE_PADRAO,
        min_df: int = MIN_DF_PADRAO,
        stop_words: str | None = STOP_WORDS_PADRAO,
    ) -> None:
        t0 = time.perf_counter()
        self.dir_artefatos: Path = resolver_dir_artefatos(dir_artefatos)
        self.sublinear_tf: bool = sublinear_tf
        self.ngram_range: tuple[int, int] = ngram_range
        self.min_df: int = min_df
        self.stop_words: str | None = stop_words

        catalogo = carregar_catalogo_ordenado(self.dir_artefatos)
        self._asins: tuple[str, ...] = tuple(catalogo["parent_asin"].astype(str).tolist())
        textos = catalogo["texto"].fillna("").astype(str).tolist()

        # Em catálogos muito pequenos (ex.: testes unitários com 2-3 itens),
        # min_df maior que o número de documentos falharia no scikit-learn.
        min_df_efetivo = min(min_df, max(1, len(textos)))
        self._vetorizador = TfidfVectorizer(
            stop_words=stop_words,
            sublinear_tf=sublinear_tf,
            ngram_range=ngram_range,
            min_df=min_df_efetivo,
            norm="l2",
            dtype=np.float32,
        )

        if textos and any(t.strip() for t in textos):
            matriz_docs = self._vetorizador.fit_transform(textos)
            # Transpor para CSR (vocab x docs) torna qv @ matriz_T proporcional
            # apenas aos termos presentes na consulta, mantendo o resultado exato.
            self._matriz_T = matriz_docs.T.tocsr()
            self._vazio = False
        else:
            self._matriz_T = None
            self._vazio = True

        self.tempo_construcao_s: float = time.perf_counter() - t0

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        """Retorna até ``k`` jogos mais similares à consulta por cosseno TF-IDF."""
        if k <= 0 or self._vazio or not consulta or not consulta.strip():
            return []

        qv = self._vetorizador.transform([consulta])
        if qv.nnz == 0:
            return []

        scores = np.asarray((qv @ self._matriz_T).toarray()).ravel()
        return selecionar_top_k(scores, self._asins, k)

    def buscar_lote(
        self,
        consultas: Sequence[str],
        k: int,
        *,
        tamanho_lote: int = 500,
    ) -> list[list[Resultado]]:
        """Executa busca em lotes com resultado idêntico ao ``buscar`` unitário."""
        if k <= 0 or self._vazio or not consultas:
            return [[] for _ in consultas]

        saida: list[list[Resultado]] = []
        n = len(consultas)
        for inicio in range(0, n, tamanho_lote):
            bloco = [str(c) if c else "" for c in consultas[inicio : inicio + tamanho_lote]]
            qv = self._vetorizador.transform(bloco)
            matriz_scores = (qv @ self._matriz_T).toarray()
            for i in range(len(bloco)):
                if not bloco[i].strip() or qv.indptr[i] == qv.indptr[i + 1]:
                    saida.append([])
                else:
                    saida.append(selecionar_top_k(matriz_scores[i], self._asins, k))
        return saida


def registrar(dir_artefatos: Path | None = None) -> None:
    """Carrega o índice TF-IDF uma única vez e registra em ``REGISTRO``."""
    pasta = resolver_dir_artefatos(dir_artefatos)
    if NOME_MOTOR in REGISTRO:
        atual = REGISTRO.obter(NOME_MOTOR)
        if getattr(atual, "dir_artefatos", None) == pasta:
            return

    buscador = _CACHE.get(pasta)
    if buscador is None:
        buscador = BuscadorTFIDF(pasta)
        _CACHE[pasta] = buscador

    REGISTRO.registrar(buscador, substituir=True)
