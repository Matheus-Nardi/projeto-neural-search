"""Utilitários compartilhados entre os motores de busca léxicos e de popularidade."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.contratos import Resultado, validar_parquet


def resolver_dir_artefatos(dir_artefatos: Path | None = None) -> Path:
    """Resolve o diretório de artefatos (None usa ``config.obter_artefatos()``)."""
    if dir_artefatos is None:
        return config.obter_artefatos().resolve()
    return Path(dir_artefatos).expanduser().resolve()


def carregar_catalogo_ordenado(dir_artefatos: Path) -> pd.DataFrame:
    """Carrega ``catalogo.parquet`` validado e ordenado por ``parent_asin`` crescente.

    Manter o catálogo ordenado por ``parent_asin`` garante que o índice inteiro
    de cada documento já sirva como chave de desempate determinística.
    """
    caminho = dir_artefatos / "catalogo.parquet"
    catalogo = validar_parquet(caminho, "catalogo")
    return catalogo.sort_values(by="parent_asin", kind="mergesort").reset_index(drop=True)


def selecionar_top_k(
    scores: np.ndarray,
    asins: tuple[str, ...],
    k: int,
) -> list[Resultado]:
    """Seleciona até ``k`` itens com ``score > 0`` ordenados por ``(-score, parent_asin)``.

    Assume que ``asins`` está ordenado em ordem crescente, de modo que desempatar
    pelo índice do array equivale a desempatar por ``parent_asin`` crescente,
    inclusive quando há empate exatamente na fronteira da posição ``k``.
    """
    if k <= 0 or len(asins) == 0:
        return []

    positivos = np.flatnonzero(scores > 0.0)
    if positivos.size == 0:
        return []

    if positivos.size <= k:
        ordem = np.lexsort((positivos, -scores[positivos]))
        top_idx = positivos[ordem]
    else:
        sub_scores = scores[positivos]
        # Encontra o k-ésimo maior score e inclui todos os empatados nessa fronteira
        limiar = np.partition(sub_scores, sub_scores.size - k)[sub_scores.size - k]
        candidatos = positivos[sub_scores >= limiar]
        ordem = np.lexsort((candidatos, -scores[candidatos]))[:k]
        top_idx = candidatos[ordem]

    return [
        Resultado(
            parent_asin=asins[int(idx)],
            posicao=pos,
            score=float(scores[int(idx)]),
        )
        for pos, idx in enumerate(top_idx, start=1)
    ]
