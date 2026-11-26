"""Pacote de preparação dos arquivos base do experimento (T01)."""

from src.dados.texto import (
    consulta_cita_titulo,
    limpar_titulo,
    normalizar_texto,
    remover_sufixo_plataforma,
)

__all__ = [
    "consulta_cita_titulo",
    "limpar_titulo",
    "normalizar_texto",
    "remover_sufixo_plataforma",
]
