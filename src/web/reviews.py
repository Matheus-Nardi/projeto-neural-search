"""Catálogo com reviews na busca (T17): segundo índice, carregado sob demanda.

Os motores sem reviews são os do registro da loja. Os motores com reviews
(``artefatos/com_reviews_uteis/catalogo.parquet``) só são construídos, numa
thread, quando alguém escolhe "Com reviews" pela primeira vez: a loja não espera
nada na subida e não gasta memória se ninguém usar a opção.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.busca._comum import resolver_dir_artefatos

logger = logging.getLogger(__name__)

SUBDIR_COM_REVIEWS = "com_reviews_uteis"
# Só os motores que leem o texto do jogo têm versão com reviews. Neural: vetores do catálogo com reviews
# (``vetores/bge_ft2_reviews_*``, mesmo modelo da F2). Híbrido: neural com reviews + BM25 com reviews, com os
# parâmetros escolhidos na validação (I03, rodada HX-B6-N5: c = 30, peso 0,25 para o BM25).
METODOS_COM_REVIEWS = ("bm25", "tfidf", "neural", "hibrido")
VETORES_COM_REVIEWS = "bge_ft2_reviews"
# Métodos que abrem com reviews quando ninguém escolhe: os que melhoram com elas (Recall@100 no teste, BM25
# 0,396 -> 0,440; TF-IDF só na validação). O neural abre sem (0,620 contra 0,615 com).
METODOS_PADRAO_COM = ("bm25", "tfidf")
C_HIBRIDO_REVIEWS, PESOS_HIBRIDO_REVIEWS = 30.0, (1.0, 0.25)
# Na subida são construídos os índices que abrem por padrão; "1" constrói todos e "0" nenhum
VAR_NA_SUBIDA = "PROJETO_REVIEWS_NA_SUBIDA"


def _classe_motor(metodo: str) -> Any:
    if metodo == "bm25":
        from src.busca.bm25 import BuscadorBM25

        return BuscadorBM25
    from src.busca.tfidf import BuscadorTFIDF

    return BuscadorTFIDF


class IndicesComReviews:
    """Motores BM25 e TF-IDF sobre o catálogo com reviews, construídos em segundo plano."""

    def __init__(self, pasta: Path | None) -> None:
        self.pasta = pasta
        self._motores: dict[str, Any] = {}
        self._erros: dict[str, str] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._trava = threading.Lock()

    @property
    def disponivel(self) -> bool:
        return self.pasta is not None and (self.pasta / "catalogo.parquet").exists()

    def estado(self, metodo: str) -> str:
        """``pronto``, ``carregando``, ``erro``, ``parado`` ou ``ausente``."""
        if not self.disponivel or metodo not in METODOS_COM_REVIEWS:
            return "ausente"
        if metodo in self._motores:
            return "pronto"
        if metodo in self._erros:
            return "erro"
        if metodo in self._threads:
            return "carregando"
        return "parado"

    def obter(self, metodo: str) -> Any | None:
        """Motor pronto ou ``None``; se ainda não começou, dispara a construção."""
        if metodo not in self._motores:
            self.iniciar(metodo)
        return self._motores.get(metodo)

    def iniciar(self, metodo: str) -> None:
        """Começa a construir o índice do método numa thread (uma vez só)."""
        if self.estado(metodo) != "parado":
            return
        with self._trava:
            if metodo in self._threads:
                return
            thread = threading.Thread(
                target=self._construir, args=(metodo,), name=f"reviews-{metodo}", daemon=True
            )
            self._threads[metodo] = thread
        thread.start()

    def _neural(self) -> Any:
        """Neural sobre o catálogo com reviews, reaproveitando o modelo já carregado pelo neural da loja."""
        from src.busca.neural import NOME_MOTOR, BuscadorNeural
        from src.contratos import REGISTRO

        base = REGISTRO.obter(NOME_MOTOR) if NOME_MOTOR in REGISTRO else None
        codificar = None
        if base is not None:
            def codificar(texto: str) -> Any:
                return base._carregar_codificador()(texto)
        return BuscadorNeural(self.pasta.parent, VETORES_COM_REVIEWS, codificador=codificar)

    def _novo_motor(self, metodo: str) -> Any:
        if metodo == "neural":
            return self._neural()
        if metodo == "hibrido":
            from src.busca.hibrido import BuscadorHibrido

            neural = self._motores.get("neural") or self._neural()
            bm25 = self._motores.get("bm25") or _classe_motor("bm25")(self.pasta)
            self._motores.setdefault("neural", neural)
            self._motores.setdefault("bm25", bm25)
            return BuscadorHibrido([neural, bm25], c=C_HIBRIDO_REVIEWS, pesos=PESOS_HIBRIDO_REVIEWS)
        return _classe_motor(metodo)(self.pasta)

    def _construir(self, metodo: str) -> None:
        t0 = time.perf_counter()
        try:
            motor = self._novo_motor(metodo)
        except Exception as exc:  # a busca mostra o erro; a loja segue
            logger.exception("Falha ao construir o índice com reviews (%s).", metodo)
            self._erros[metodo] = str(exc)
            return
        self._motores[metodo] = motor
        logger.warning("Índice com reviews (%s) pronto em %.1f s.", metodo, time.perf_counter() - t0)

    def esperar(self, metodo: str | None = None, timeout: float | None = None) -> None:
        """Bloqueia até o(s) índice(s) ficarem prontos (usado nos testes)."""
        for nome, thread in list(self._threads.items()):
            if metodo is None or nome == metodo:
                thread.join(timeout)

    def erro(self, metodo: str) -> str | None:
        return self._erros.get(metodo)

    def texto(self, parent_asin: str, segmentos: Any = None) -> str | None:
        """Texto do jogo no catálogo com reviews (para o destaque na página do jogo).

        Usa ``segmentos.parquet`` (T16, ~0,1 s) quando existe: as partes unidas por
        espaço reproduzem o catálogo com reviews. Sem ele, lê o catálogo (~0,8 s).
        """
        if not self.disponivel:
            return None
        if segmentos is not None and segmentos.disponivel:
            jogo = segmentos.obter_jogo(parent_asin)
            if jogo is not None:
                return " ".join(p["texto"] for p in [*jogo["partes_sem"], *jogo["reviews"]])
        df = pd.read_parquet(
            self.pasta / "catalogo.parquet",
            columns=["texto"],
            filters=[("parent_asin", "==", str(parent_asin))],
        )
        return None if df.empty else str(df["texto"].iloc[0] or "")


class RegistroComReviews:
    """Imita o registro de motores (``in`` e ``obter``) com os motores com reviews."""

    def __init__(self, indices: IndicesComReviews) -> None:
        self.indices = indices

    def __contains__(self, metodo: str) -> bool:
        return self.indices.obter(metodo) is not None

    def obter(self, metodo: str) -> Any:
        return self.indices.obter(metodo)


def abre_com_reviews(escolha: str, metodo: str) -> bool:
    """Texto aplicado: a escolha explícita ou, sem ela, o padrão do método."""
    return escolha == "com" or (not escolha and metodo in METODOS_PADRAO_COM)


def carregar_indices_com_reviews(dir_artefatos: Path | None = None) -> IndicesComReviews:
    """Cria o gerenciador, sem construir nada (ver ``construir_na_subida``)."""
    pasta = resolver_dir_artefatos(dir_artefatos) / SUBDIR_COM_REVIEWS
    return IndicesComReviews(pasta if pasta.is_dir() else None)


def construir_na_subida(indices: IndicesComReviews) -> None:
    """Começa a construir, em segundo plano, os índices que a demo abre por padrão."""
    na_subida = os.environ.get(VAR_NA_SUBIDA, "").strip()
    if na_subida != "0":
        for metodo in METODOS_COM_REVIEWS if na_subida == "1" else METODOS_PADRAO_COM:
            indices.iniciar(metodo)


def movimento(posicao: int, antes: int | None, tamanho_lista: int) -> dict[str, Any]:
    """Selo do card: compara a posição com reviews com a da mesma busca sem reviews.

    ``antes`` é a posição sem reviews no top 100 (``None`` = fora dele). "Entrou"
    quer dizer que o jogo não estava na lista exibida sem reviews.
    """
    if antes is None or antes > tamanho_lista:
        era = "fora do top 100" if antes is None else f"#{antes}"
        return {"tipo": "entrou", "texto": "entrou", "titulo": f"Sem reviews: {era}"}
    if posicao < antes:
        return {"tipo": "subiu", "texto": f"subiu {antes - posicao}", "titulo": f"Sem reviews: #{antes}"}
    if posicao > antes:
        return {"tipo": "caiu", "texto": f"caiu {posicao - antes}", "titulo": f"Sem reviews: #{antes}"}
    return {"tipo": "manteve", "texto": "manteve", "titulo": f"Sem reviews: #{antes}"}
