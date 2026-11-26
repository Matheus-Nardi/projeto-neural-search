"""Rotas da loja inicial (jogos mais populares) e verificação de saúde."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.web.dependencias import contexto_base, obter_estado, templates

router = APIRouter()

EXEMPLOS_CONSULTA = (
    "open world rpg with crafting and deep story",
    "fast arcade racing game with car tuning",
    "cozy farming simulation and pixel art",
    "tactical strategy base building",
)


@router.get("/", response_class=HTMLResponse)
def pagina_inicial(
    request: Request,
    limite: int = Query(default=24, ge=4, le=100),
) -> HTMLResponse:
    """Exibe os jogos mais populares do treino usando ``popularidade.parquet``."""
    estado = obter_estado(request)
    populares = estado.catalogo.obter_populares(limite=limite)

    ctx = contexto_base(request, titulo_pagina="Amazontins — Jogos Populares")
    ctx.update(
        {
            "populares": populares,
            "limite": limite,
            "exemplos_consulta": EXEMPLOS_CONSULTA,
        }
    )
    return templates.TemplateResponse(request, "loja.html", ctx)


@router.get("/saude", response_class=JSONResponse)
def verificar_saude(request: Request) -> JSONResponse:
    """Endpoint leve de status para monitoramento e container Docker."""
    estado = obter_estado(request)
    return JSONResponse(
        {
            "status": "ok",
            "total_jogos": estado.catalogo.total_jogos,
            "popularidade_real": estado.catalogo.popularidade_real_disponivel,
            "dados_sinteticos": estado.catalogo.dados_sinteticos,
            "usando_motor_falso": estado.motores.usando_motor_falso,
            "motores": [m["nome"] for m in estado.motores.listar_motores()],
        }
    )
