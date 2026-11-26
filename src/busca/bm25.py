"""Motor de busca léxica por BM25 usando ``bm25s`` (T02).

Indexa o campo ``texto`` de ``catalogo.parquet`` e ordena os candidatos por
score BM25 decrescente, com desempate determinístico por ``parent_asin``
crescente.

Variante em relação ao BM25 padrão: cada termo da consulta é multiplicado pela
sua contagem na consulta e também pelo IDF (ver ``scripts/tuning_bm25.py``).
"""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.busca._comum import (
    carregar_catalogo_ordenado,
    resolver_dir_artefatos,
    selecionar_top_k,
)
from src.contratos import REGISTRO, Resultado

NOME_MOTOR: str = "bm25"

# Parâmetros padrão fixados na validação (grade em consultas_val.parquet)
K1_PADRAO: float = 4.0
B_PADRAO: float = 0.6
METHOD_PADRAO: str = "lucene"
# "sklearn" = as 318 palavras do scikit-learn; "en" = as 33 do bm25s
STOPWORDS_PADRAO: str = "sklearn"
IDF_CONSULTA_PADRAO: bool = True
# Mesma expressão de palavra usada por ``bm25s.tokenize`` (padrão do bm25s)
TOKEN_PATTERN: str = r"(?u)\b\w\w+\b"

# Cache em memória por diretório de artefatos para carregar o índice uma única vez
_CACHE: dict[Path, BuscadorBM25] = {}


def _tokens_com_posicao(texto: str, padrao: str = TOKEN_PATTERN) -> list[tuple[str, int, int]]:
    """Tokeniza como o ``bm25s`` (minúsculas + regex) devolvendo posições no texto ORIGINAL.

    Cada item é ``(token_minusculo, inicio, fim)`` com ``texto[inicio:fim]`` sendo o
    trecho original. Se ``str.lower`` mudar o tamanho do texto, as posições são
    remapeadas caractere a caractere. Não remove stopwords.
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
        idf_consulta: bool = IDF_CONSULTA_PADRAO,
    ) -> None:
        t0 = time.perf_counter()
        self.dir_artefatos: Path = resolver_dir_artefatos(dir_artefatos)
        self.k1: float = k1
        self.b: float = b
        self.method: str = method
        self.stopwords: str | list[str] | None = stopwords
        self.idf_consulta: bool = idf_consulta
        self._lista_stopwords = (
            sorted(ENGLISH_STOP_WORDS) if stopwords == "sklearn" else stopwords
        )

        catalogo = carregar_catalogo_ordenado(self.dir_artefatos)
        self._asins: tuple[str, ...] = tuple(catalogo["parent_asin"].astype(str).tolist())
        self._idx_por_asin: dict[str, int] = {a: i for i, a in enumerate(self._asins)}
        textos = catalogo["texto"].fillna("").astype(str).tolist()

        if textos and any(t.strip() for t in textos):
            tokens_corpus = bm25s.tokenize(
                textos,
                stopwords=self._lista_stopwords,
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
            stopwords=self._lista_stopwords,
            return_ids=False,
            show_progress=False,
        )[0]
        if not tokens:
            return []

        dados = self._indice.scores["data"]
        indices = self._indice.scores["indices"]
        scores = np.zeros(len(self._asins), dtype=np.float32)
        for termo, mult in Counter(tokens).items():
            faixa = self._faixa_do_termo(termo)
            if faixa is None:
                continue
            ini, fim = faixa
            peso = mult * self._peso_idf(fim - ini)
            scores[indices[ini:fim]] += np.float32(peso) * dados[ini:fim]
        return selecionar_top_k(scores, self._asins, k)

    def _faixa_do_termo(self, termo: str) -> tuple[int, int] | None:
        """Intervalo do termo na matriz esparsa do índice (``None`` se desconhecido)."""
        indptr = self._indice.scores["indptr"]
        tid = self._indice.vocab_dict.get(termo)
        if tid is None or tid >= len(indptr) - 1:
            return None
        return int(indptr[tid]), int(indptr[tid + 1])

    def _peso_idf(self, df: int) -> float:
        """IDF (fórmula do Lucene) aplicado ao termo da consulta; 1.0 se desligado."""
        if not self.idf_consulta:
            return 1.0
        n = len(self._asins)
        return float(np.log(1 + (n - df + 0.5) / (df + 0.5)))

    def explicar(
        self,
        consulta: str,
        parent_asin: str,
        texto: str | None = None,
    ) -> dict[str, Any]:
        """Explica o score de ``buscar`` para um jogo: contribuição de cada termo.

        O score do jogo é a soma, sobre os termos da consulta, de
        ``m × IDF × score do termo no jogo`` (matriz esparsa do ``bm25s``), em que
        ``m`` é quantas vezes o termo aparece na consulta. Usa o
        tokenizador, o vocabulário e os parâmetros (k1, b, método) já carregados.

        Se ``texto`` (o mesmo ``texto`` do catálogo) for informado, devolve também
        ``trechos`` (posições ``[inicio, fim)`` no texto original de cada ocorrência
        de termo com contribuição) e ``ocorrencias_jogo`` por termo.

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
                "k1": self.k1,
                "b": self.b,
                "method": self.method,
                "stopwords": self.stopwords,
                "peso_consulta": "contagem × IDF" if self.idf_consulta else "contagem",
            },
            "trechos": [],
        }
        if self._vazio or not consulta or not consulta.strip():
            return resultado

        tokens = bm25s.tokenize(
            [consulta],
            stopwords=self._lista_stopwords,
            return_ids=False,
            show_progress=False,
        )[0]
        contagem = Counter(tokens)  # preserva a ordem de primeira aparição

        matriz = self._indice.scores
        dados, indices, indptr = matriz["data"], matriz["indices"], matriz["indptr"]
        n_docs = int(matriz["num_docs"])
        vocab = self._indice.vocab_dict
        base_ausencia = self._indice.nonoccurrence_array  # None no método lucene

        termos: list[dict[str, Any]] = []
        sem: list[dict[str, str]] = []
        for termo, mult in contagem.items():
            tid = vocab.get(termo)
            if tid is None:
                sem.append({"termo": termo, "motivo": "fora do vocabulário (nenhum jogo contém)"})
                continue
            ini, fim = int(indptr[tid]), int(indptr[tid + 1])
            pos = np.flatnonzero(indices[ini:fim] == idx)
            base = float(base_ausencia[tid]) if base_ausencia is not None else 0.0
            por_ocorrencia = base + (float(dados[ini + int(pos[0])]) if pos.size else 0.0)
            peso_idf = self._peso_idf(fim - ini)
            contribuicao = mult * peso_idf * por_ocorrencia
            if contribuicao <= 0.0:
                sem.append({"termo": termo, "motivo": "ausente neste jogo"})
                continue
            termos.append(
                {
                    "termo": termo,
                    "tipo": "unigrama",
                    "contribuicao": contribuicao,
                    "score_por_ocorrencia": por_ocorrencia,
                    "ocorrencias_consulta": int(mult),
                    "idf_consulta": peso_idf,
                    "jogos_com_termo": fim - ini,
                    "n_jogos": n_docs,
                }
            )

        # Palavras da consulta descartadas como stopword (não viram token algum)
        aceitos = set(contagem)
        vistas: set[str] = set()
        for palavra, _, _ in _tokens_com_posicao(consulta):
            if palavra not in aceitos and palavra not in vistas:
                vistas.add(palavra)
                sem.append({"termo": palavra, "motivo": "stopword (ignorada pelo motor)"})

        score = float(sum(t["contribuicao"] for t in termos))
        for t in termos:
            t["percentual"] = 100.0 * t["contribuicao"] / score if score > 0 else 0.0
        termos.sort(key=lambda t: (-t["contribuicao"], t["termo"]))
        resultado.update({"score": score, "termos": termos, "sem_contribuicao": sem})

        if texto is not None and termos:
            contrib = {t["termo"]: t["contribuicao"] for t in termos}
            ocorrencias: Counter[str] = Counter()
            trechos: list[dict[str, Any]] = []
            for token, ini, fim in _tokens_com_posicao(texto):
                if token in contrib:
                    ocorrencias[token] += 1
                    trechos.append(
                        {
                            "inicio": ini,
                            "fim": fim,
                            "termo": token,
                            "tipo": "unigrama",
                            "contribuicao": contrib[token],
                        }
                    )
            for t in termos:
                t["ocorrencias_jogo"] = int(ocorrencias[t["termo"]])
            resultado["trechos"] = trechos
        return resultado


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
