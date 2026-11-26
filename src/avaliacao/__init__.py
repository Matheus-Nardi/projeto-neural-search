"""Pacote de avaliação do experimento (T03)."""

from __future__ import annotations

from typing import Any

from src.avaliacao.metricas import (
    METRICAS_AGREGADAS,
    METRICAS_POR_CONSULTA,
    N_BOOTSTRAP_PADRAO,
    PREFIXO_ASIN_SINTETICO,
    SEED_PADRAO,
    SEGMENTOS,
    TODAS_METRICAS,
    IndiceDiversidadeTFIDF,
    avaliar_metodo,
    bootstrap_ic,
    bootstrap_ic_matriz,
    calcular_novidade_por_item,
    validar_entradas_avaliacao,
    verificar_salvaguarda_sinteticos,
)


def __getattr__(nome: str) -> Any:
    """Importação sob demanda de ``avaliar_split`` sem avisos em ``python -m``."""
    if nome == "avaliar_split":
        from src.avaliacao.avaliar import avaliar_split

        return avaliar_split
    raise AttributeError(f"module {__name__!r} has no attribute {nome!r}")


__all__ = [
    "IndiceDiversidadeTFIDF",
    "METRICAS_AGREGADAS",
    "METRICAS_POR_CONSULTA",
    "N_BOOTSTRAP_PADRAO",
    "PREFIXO_ASIN_SINTETICO",
    "SEED_PADRAO",
    "SEGMENTOS",
    "TODAS_METRICAS",
    "avaliar_metodo",
    "avaliar_split",
    "bootstrap_ic",
    "bootstrap_ic_matriz",
    "calcular_novidade_por_item",
    "validar_entradas_avaliacao",
    "verificar_salvaguarda_sinteticos",
]
