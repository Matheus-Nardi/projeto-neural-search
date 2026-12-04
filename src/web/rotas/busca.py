"""Rota de busca de jogos com suporte a HTML completo e fragmentos HTMX."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from src.web.dependencias import contexto_base, obter_estado, templates
from src.web.explicacao import CATALOGO_COM
from src.web.motores import rotulo_motor
from src.web.reviews import METODOS_COM_REVIEWS, abre_com_reviews, movimento
from src.web.rotas.loja import EXEMPLOS_CONSULTA

router = APIRouter()


def _enriquecer_resultados(
    resultados_brutos: list[Any],
    fonte_catalogo: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combina cada ``Resultado`` com os metadados do catálogo para exibição."""
    itens: list[dict[str, Any]] = []
    for res in resultados_brutos:
        meta = fonte_catalogo.get(res.parent_asin)
        if meta is None:
            meta = {
                "parent_asin": res.parent_asin,
                "titulo": f"Jogo {res.parent_asin}",
                "texto": "",
                "imagem": None,
                "preco": None,
                "nota_media_treino": None,
                "n_reviews_treino": 0,
            }
        else:
            meta = dict(meta)

        meta["posicao_busca"] = int(res.posicao)
        meta["score"] = float(res.score)
        itens.append(meta)
    return itens


def _anotar_termos(buscador: Any, consulta: str, itens: list[dict[str, Any]]) -> None:
    """Anexa a cada resultado as palavras que mais pesaram (só motores com ``explicar``).

    Fica fora do tempo medido da busca.
    """
    explicar = getattr(buscador, "explicar", None)
    if not callable(explicar):
        return
    for item in itens:
        try:
            termos = explicar(consulta, item["parent_asin"])["termos"]
        except KeyError:
            continue
        item["termos"] = [t["termo"] for t in termos[:3]]


def _marcar_movimento(
    sem_reviews: Any, consulta: str, itens: list[dict[str, Any]], k: int
) -> dict[str, int]:
    """Compara com a mesma busca sem reviews (top 100) e anota o selo de cada card."""
    antes = {r.parent_asin: int(r.posicao) for r in sem_reviews.buscar(consulta, 100)}
    for item in itens:
        item["movimento"] = movimento(item["posicao_busca"], antes.get(item["parent_asin"]), k)
    lista_sem = {a for a, p in antes.items() if p <= k}
    lista_com = {item["parent_asin"] for item in itens}
    return {"entraram": len(lista_com - lista_sem), "sairam": len(lista_sem - lista_com)}


@router.get("/buscar", response_class=HTMLResponse)
def buscar_jogos(
    request: Request,
    q: str = Query(default="", max_length=2000),
    metodo: str = Query(default=""),
    k: int = Query(default=20, ge=1, le=100),
    catalogo: str = Query(default="", max_length=10),
) -> HTMLResponse:
    """Executa a busca no motor escolhido e renderiza página ou parcial HTMX.

    Sem ``catalogo``, cada método abre no texto em que se saiu melhor
    (``METODOS_PADRAO_COM``). ``catalogo=com`` ou ``sem`` é a escolha explícita; só
    em ``com`` os cards marcam o movimento em relação à mesma busca sem reviews.
    """
    estado = obter_estado(request)
    consulta = q.strip()
    indices = estado.com_reviews
    opcao_reviews = bool(indices and indices.disponivel)
    # A escolha explícita vale para as próximas buscas; trocar de método volta ao padrão dele
    escolha = catalogo if (catalogo in (CATALOGO_COM, "sem") and opcao_reviews) else ""
    situacao_reviews: str | None = None
    resumo_reviews: dict[str, int] | None = None

    metodo_escolhido = metodo.strip() or estado.motores.motor_padrao()
    usar_com = opcao_reviews and abre_com_reviews(escolha, metodo_escolhido)
    catalogo_pedido = CATALOGO_COM if usar_com else ""
    erro_motor: str | None = None
    resultados: list[dict[str, Any]] = []
    tempo_ms: float | None = None
    motor_falso_usado = estado.motores.eh_motor_falso(metodo_escolhido)

    if metodo_escolhido not in estado.motores.registro:
        erro_motor = (
            f"O motor '{metodo_escolhido}' não está disponível no registro. "
            "Escolha um dos motores ativos na barra de busca."
        )
        motor_falso_usado = estado.motores.usando_motor_falso
    elif consulta:
        buscador = estado.motores.registro.obter(metodo_escolhido)
        sem_reviews = buscador
        if catalogo_pedido and metodo_escolhido in METODOS_COM_REVIEWS:
            buscador = indices.obter(metodo_escolhido)  # None enquanto o índice é construído
            if buscador is None:
                situacao_reviews = indices.estado(metodo_escolhido)

        if buscador is not None:
            t0 = time.perf_counter()
            brutos = buscador.buscar(consulta, k)
            tempo_ms = (time.perf_counter() - t0) * 1000.0

            fonte_catalogo = (
                estado.motores.catalogo_falso
                if motor_falso_usado
                else estado.catalogo.itens_por_asin
            )
            resultados = _enriquecer_resultados(brutos, fonte_catalogo)
            _anotar_termos(buscador, consulta, resultados)
            if buscador is not sem_reviews:
                resumo_reviews = _marcar_movimento(sem_reviews, consulta, resultados, k)

    ctx = contexto_base(
        request,
        titulo_pagina=(
            f"Busca: {consulta} — Amazontins"
            if consulta
            else "Buscar jogos — Amazontins"
        ),
        consulta=consulta,
        metodo_selecionado=metodo_escolhido,
        motor_em_uso_falso=motor_falso_usado,
    )
    ctx.update(
        {
            "rotulo_metodo": rotulo_motor(metodo_escolhido),
            "k": k,
            "resultados": resultados,
            "tempo_ms": tempo_ms,
            "erro_motor": erro_motor,
            "exemplos_consulta": EXEMPLOS_CONSULTA,
            "opcao_reviews": opcao_reviews,
            "catalogo": catalogo_pedido,
            "escolha_catalogo": escolha,
            "metodo_com_reviews": metodo_escolhido in METODOS_COM_REVIEWS,
            # O link dos cards só leva o catálogo quando ele foi de fato aplicado
            "catalogo_cards": escolha if metodo_escolhido in METODOS_COM_REVIEWS else "",
            "situacao_reviews": situacao_reviews,
            "erro_reviews": indices.erro(metodo_escolhido) if indices else None,
            "resumo_reviews": resumo_reviews,
        }
    )

    eh_htmx = request.headers.get("HX-Request", "").lower() == "true"
    template_alvo = "partials/resultados_busca.html" if eh_htmx else "buscar.html"
    return templates.TemplateResponse(request, template_alvo, ctx)
