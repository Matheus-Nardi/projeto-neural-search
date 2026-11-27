"""Página de detalhes do jogo, explicação léxica (T14) e comparação de texto (T16)."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from src.web.dependencias import contexto_base, obter_estado, templates
from src.web.explicacao import (
    METODOS_LEXICOS,
    link_aba_jogo,
    montar_bloco,
    parametros_query,
)
from src.web.motores import rotulo_motor

router = APIRouter()


@router.get("/jogo/{parent_asin}", response_class=HTMLResponse)
def detalhes_jogo(
    request: Request,
    parent_asin: str,
    q: str = Query(default="", max_length=2000),
    metodo: str = Query(default="", max_length=100),
    aba: str = Query(default="detalhes", max_length=30),
) -> HTMLResponse:
    """Metadados do jogo, explicação léxica (com ``q``) e aba de comparação de texto."""
    estado = obter_estado(request)
    consulta = q.strip()
    origem = metodo.strip()
    aba_ativa = "comparar" if aba.strip().lower() == "comparar" else "detalhes"
    item = estado.catalogo.obter_item(parent_asin)
    segmentos_disponiveis = bool(estado.segmentos and estado.segmentos.disponivel)

    ctx = contexto_base(
        request,
        titulo_pagina=(
            f"{item['titulo']} — detalhes — Amazontins" if item else "Jogo não encontrado — Amazontins"
        ),
        consulta=consulta,
        metodo_selecionado=origem or None,
    )
    ctx.update(
        {
            "item": item,
            "parent_asin": parent_asin,
            "metodo_origem": origem,
            "rotulo_origem": rotulo_motor(origem) if origem else "",
            "origem_nao_lexica": bool(consulta and origem and origem not in METODOS_LEXICOS),
            "link_voltar": (
                f"/buscar?{parametros_query(consulta, origem)}" if consulta else "/"
            ),
            "aba_ativa": aba_ativa,
            "segmentos_disponiveis": segmentos_disponiveis,
            "mostrar_abas": segmentos_disponiveis or aba_ativa == "comparar",
            "link_aba_detalhes": link_aba_jogo(parent_asin, "detalhes", consulta, origem),
            "link_aba_comparar": link_aba_jogo(parent_asin, "comparar", consulta, origem),
            "comparacao_texto": None,
            "blocos": [],
        }
    )

    if item is None:
        return templates.TemplateResponse(request, "jogo.html", ctx, status_code=404)

    if aba_ativa == "comparar":
        if segmentos_disponiveis and estado.segmentos is not None:
            ctx["comparacao_texto"] = estado.segmentos.obter_jogo(item["parent_asin"])
        return templates.TemplateResponse(request, "jogo.html", ctx)

    if consulta:
        # O método usado na busca vem primeiro (e define as cores); sem ele, o BM25.
        principal = origem if origem in METODOS_LEXICOS else "bm25"
        ordem = [principal, *(m for m in METODOS_LEXICOS if m != principal)]
        cores: dict[str, str] = {}
        ctx["blocos"] = [
            montar_bloco(
                estado.motores.registro, nome, consulta, item["parent_asin"], item["texto"], cores
            )
            for nome in ordem
        ]
        ctx["tem_neural"] = "neural" in estado.motores.registro
    return templates.TemplateResponse(request, "jogo.html", ctx)

