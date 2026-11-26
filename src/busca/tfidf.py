"""Motor de busca léxica por TF-IDF com similaridade de cosseno (T02).

Indexa o campo ``texto`` de ``catalogo.parquet`` com ``TfidfVectorizer`` e
ordena os candidatos por similaridade de cosseno decrescente, com desempate
determinístico por ``parent_asin`` crescente.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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


def _tokens_com_posicao(texto: str, padrao: str) -> list[tuple[str, int, int]]:
    """Tokeniza como o scikit-learn (minúsculas + regex) devolvendo posições no texto ORIGINAL.

    Cada item é ``(token_minusculo, inicio, fim)`` com ``texto[inicio:fim]`` sendo o
    trecho original. Se ``str.lower`` mudar o tamanho do texto (ex.: ``İ``), as
    posições são remapeadas caractere a caractere para continuarem válidas.
    """
    minusculo = texto.lower()
    origem: list[int] | None = None
    if len(minusculo) != len(texto):
        partes: list[str] = []
        origem = []
        for i, ch in enumerate(texto):
            baixo = ch.lower()
            partes.append(baixo)
            origem.extend([i] * len(baixo))
        minusculo = "".join(partes)

    saida: list[tuple[str, int, int]] = []
    for m in re.finditer(padrao, minusculo):
        ini, fim = m.start(), m.end()
        if origem is not None:
            ini, fim = origem[ini], origem[fim - 1] + 1
        saida.append((m.group(0), ini, fim))
    return saida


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
        self._idx_por_asin: dict[str, int] = {a: i for i, a in enumerate(self._asins)}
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

    def explicar(
        self,
        consulta: str,
        parent_asin: str,
        texto: str | None = None,
    ) -> dict[str, Any]:
        """Explica o score de ``buscar`` para um jogo: contribuição de cada termo.

        O score do jogo é ``sum_t  q_t * d_t``, onde ``q_t`` é o peso do termo ``t``
        no vetor L2 da consulta e ``d_t`` o peso dele no vetor L2 do jogo (o mesmo
        produto interno feito em ``buscar``). Cada parcela é a contribuição do termo
        (unigramas e bigramas). Usa o vetorizador e os parâmetros já carregados.

        Se ``texto`` (o mesmo ``texto`` do catálogo) for informado, devolve também
        ``trechos``: posições ``[inicio, fim)`` no texto original de cada ocorrência
        de termo com contribuição. O bigrama é formado depois de remover stopwords,
        então cobre o trecho original entre as duas palavras (ex.: "call of duty"
        cobre o bigrama "call duty").

        Retorna um dict com ``metodo``, ``parent_asin``, ``score`` (soma das
        contribuições), ``termos`` (ordenados por contribuição), ``sem_contribuicao``
        (termos da consulta sem peso e o motivo), ``parametros`` e ``trechos``.
        Levanta ``KeyError`` se ``parent_asin`` não estiver no catálogo indexado.
        """
        idx = self._idx_por_asin.get(str(parent_asin))
        if idx is None:
            raise KeyError(parent_asin)

        resultado: dict[str, Any] = {
            "metodo": NOME_MOTOR,
            "parent_asin": str(parent_asin),
            "score": 0.0,
            "termos": [],
            "sem_contribuicao": [],
            "parametros": {
                "sublinear_tf": self.sublinear_tf,
                "ngram_range": list(self.ngram_range),
                "min_df": self.min_df,
                "stop_words": self.stop_words,
                "norma": "l2",
            },
            "trechos": [],
        }
        if self._vazio or not consulta or not consulta.strip():
            return resultado

        vet = self._vetorizador
        vocabulario = vet.vocabulary_
        analisador = vet.build_analyzer()
        stop = vet.get_stop_words() or frozenset()

        termos_consulta = analisador(consulta)
        contagem = Counter(termos_consulta)  # preserva a ordem de primeira aparição
        qv = vet.transform([consulta])

        ids_termos = {t: vocabulario[t] for t in contagem if t in vocabulario}
        pesos_q: dict[str, float] = {}
        pesos_d: dict[str, float] = {}
        if ids_termos:
            ids = list(ids_termos.values())
            q_linha = np.asarray(qv[:, ids].toarray()).ravel()
            d_coluna = np.asarray(self._matriz_T[ids][:, idx].toarray()).ravel()
            for t, q, d in zip(ids_termos, q_linha, d_coluna):
                pesos_q[t] = float(q)
                pesos_d[t] = float(d)

        termos: list[dict[str, Any]] = []
        sem: list[dict[str, str]] = []
        for t in contagem:
            if t not in vocabulario:
                sem.append(
                    {
                        "termo": t,
                        "motivo": (
                            "fora do vocabulário (aparece em menos de "
                            f"{self.min_df} jogos do catálogo)"
                        ),
                    }
                )
                continue
            contribuicao = pesos_q[t] * pesos_d[t]
            if contribuicao <= 0.0:
                sem.append({"termo": t, "motivo": "ausente neste jogo"})
                continue
            termos.append(
                {
                    "termo": t,
                    "tipo": "bigrama" if " " in t else "unigrama",
                    "contribuicao": contribuicao,
                    "peso_consulta": pesos_q[t],
                    "peso_documento": pesos_d[t],
                    "idf": float(vet.idf_[vocabulario[t]]),
                    "ocorrencias_consulta": int(contagem[t]),
                }
            )

        # Palavras da consulta descartadas como stopword (não viram termo algum)
        vistas: set[str] = set()
        for palavra, _, _ in _tokens_com_posicao(consulta, vet.token_pattern):
            if palavra in stop and palavra not in vistas:
                vistas.add(palavra)
                sem.append({"termo": palavra, "motivo": "stopword (ignorada pelo motor)"})

        score = float(sum(t["contribuicao"] for t in termos))
        for t in termos:
            t["percentual"] = 100.0 * t["contribuicao"] / score if score > 0 else 0.0
        termos.sort(key=lambda t: (-t["contribuicao"], t["termo"]))

        resultado.update({"score": score, "termos": termos, "sem_contribuicao": sem})

        if texto is not None and termos:
            contrib = {t["termo"]: t["contribuicao"] for t in termos}
            mantidos = [
                tok
                for tok in _tokens_com_posicao(texto, vet.token_pattern)
                if tok[0] not in stop
            ]
            n_min, n_max = self.ngram_range
            trechos: list[dict[str, Any]] = []
            for n in range(n_min, n_max + 1):
                for i in range(len(mantidos) - n + 1):
                    termo = " ".join(tok[0] for tok in mantidos[i : i + n])
                    if termo in contrib:
                        trechos.append(
                            {
                                "inicio": mantidos[i][1],
                                "fim": mantidos[i + n - 1][2],
                                "termo": termo,
                                "tipo": "bigrama" if n > 1 else "unigrama",
                                "contribuicao": contrib[termo],
                            }
                        )
            trechos.sort(key=lambda tr: (tr["inicio"], tr["fim"]))
            resultado["trechos"] = trechos
        return resultado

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
