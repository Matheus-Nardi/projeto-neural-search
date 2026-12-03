"""Página de detalhes do jogo, explicação léxica (T14) e comparação de texto (T16)."""

from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from src.web.dependencias import contexto_base, obter_estado, templates
from src.web.explicacao import (
    CATALOGO_COM,
    METODOS_LEXICOS,
    link_aba_jogo,
    montar_bloco,
    parametros_query,
)
from src.web.explicacao_neural import explicar as explicar_neural
from src.web.motores import rotulo_motor
from src.web.reviews import RegistroComReviews, abre_com_reviews

router = APIRouter()


@router.get("/jogo/{parent_asin}", response_class=HTMLResponse)
def detalhes_jogo(
    request: Request,
    parent_asin: str,
    q: str = Query(default="", max_length=2000),
    metodo: str = Query(default="", max_length=100),
    aba: str = Query(default="detalhes", max_length=30),
    catalogo: str = Query(default="", max_length=10),
) -> HTMLResponse:
    """Metadados do jogo, explicação léxica (com ``q``) e aba de comparação de texto."""
    estado = obter_estado(request)
    consulta = q.strip()
    origem = metodo.strip()
    aba_ativa = "comparar" if aba.strip().lower() == "comparar" else "detalhes"
    item = estado.catalogo.obter_item(parent_asin)
    segmentos_disponiveis = bool(estado.segmentos and estado.segmentos.disponivel)
    # T17: a explicação usa o mesmo texto da busca (escolha explícita ou padrão do método de origem)
    indices = estado.com_reviews
    opcao_reviews = bool(indices and indices.disponivel)
    escolha = catalogo if (catalogo in (CATALOGO_COM, "sem") and opcao_reviews) else ""
    catalogo = CATALOGO_COM if (opcao_reviews and abre_com_reviews(escolha, origem)) else ""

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
                f"/buscar?{parametros_query(consulta, origem, escolha)}" if consulta else "/"
            ),
            "aba_ativa": aba_ativa,
            "segmentos_disponiveis": segmentos_disponiveis,
            "mostrar_abas": segmentos_disponiveis or aba_ativa == "comparar",
            "link_aba_detalhes": link_aba_jogo(parent_asin, "detalhes", consulta, origem, escolha),
            "link_aba_comparar": link_aba_jogo(parent_asin, "comparar", consulta, origem, escolha),
            "catalogo": catalogo,
            "escolha_catalogo": escolha,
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
        registro, texto = estado.motores.registro, item["texto"]
        if catalogo:
            registro = RegistroComReviews(indices)
            texto = indices.texto(item["parent_asin"], estado.segmentos) or item["texto"]
        ctx["blocos"] = [
            montar_bloco(registro, nome, consulta, item["parent_asin"], texto, cores)
            for nome in ordem
        ]
        if catalogo:
            for bloco in ctx["blocos"]:
                if indices.estado(bloco["metodo"]) in ("parado", "carregando"):
                    bloco["erro"] = "Índice com reviews ainda em construção; recarregue em alguns segundos."
        ctx["tem_neural"] = "neural" in estado.motores.registro
        ctx["neural_principal"] = ctx["tem_neural"] and origem in ("neural", "hibrido")
        ctx["link_neural"] = (
            f"/jogo/{quote(item['parent_asin'], safe='')}/neural?{parametros_query(consulta, '', catalogo)}"
        )
    return templates.TemplateResponse(request, "jogo.html", ctx)



@router.get("/jogo/{parent_asin}/neural", response_class=HTMLResponse)
def explicacao_neural(
    request: Request,
    parent_asin: str,
    q: str = Query(min_length=1, max_length=2000),
    catalogo: str = Query(default="", max_length=10),
) -> HTMLResponse:
    """Bloco da explicação neural, pedido pela página do jogo (roda o modelo dezenas de vezes)."""
    estado = obter_estado(request)
    indices = estado.com_reviews
    item = estado.catalogo.obter_item(parent_asin)
    com = catalogo == CATALOGO_COM and indices and indices.disponivel
    registro = RegistroComReviews(indices) if com else estado.motores.registro
    if item is None:
        dados = {"erro": "Jogo não encontrado."}
    elif "neural" not in registro:
        dados = {"erro": "Índice neural com reviews ainda em construção; recarregue em alguns segundos."
                 if com else "O motor neural não está disponível nesta máquina."}
    else:
        texto = (indices.texto(parent_asin, estado.segmentos) if com else None) or item["texto"]
        lexico = registro.obter("bm25") if "bm25" in registro else None
        dados = explicar_neural(registro.obter("neural"), q.strip(), parent_asin, texto, estado.catalogo, lexico)
    return templates.TemplateResponse(
        request,
        "partials/explicacao_neural.html",
        {"n": dados, "consulta": q.strip(), "catalogo": CATALOGO_COM if com else ""},
    )
