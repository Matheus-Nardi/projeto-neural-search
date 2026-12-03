"""Estado compartilhado, templates Jinja2 e utilitários de navegação da web."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.templating import Jinja2Templates

from src.web.dados import LeitorSegmentos, RepositorioCatalogo
from src.web.explicacao import link_jogo
from src.web.motores import GerenciadorMotores
from src.web.reviews import IndicesComReviews

DIR_WEB = Path(__file__).resolve().parent
DIR_TEMPLATES = DIR_WEB / "templates"
DIR_STATIC = DIR_WEB / "static"


@dataclass
class EstadoWeb:
    """Estado inicializado uma vez no startup e acessível por todas as rotas."""

    dir_artefatos: Path | None
    catalogo: RepositorioCatalogo
    motores: GerenciadorMotores
    segmentos: LeitorSegmentos | None = None
    # T17: índices sobre o catálogo com reviews, construídos sob demanda
    com_reviews: IndicesComReviews | None = None


def _filtro_preco_usd(valor: float | None) -> str:
    if valor is None:
        return "Preço não informado"
    return f"US$ {valor:,.2f}"


def _filtro_nota(valor: float | None) -> str:
    if valor is None:
        return "Sem nota no treino"
    return f"{valor:.1f}"


def _filtro_inteiro(valor: int | None) -> str:
    if valor is None:
        return "0"
    return f"{int(valor):,}".replace(",", ".")


def _filtro_resumo(texto: str | None, limite: int = 180) -> str:
    if not texto:
        return "Sem descrição disponível no catálogo."
    limpo = " ".join(str(texto).split())
    if len(limpo) <= limite:
        return limpo
    return limpo[: limite - 1].rstrip() + "…"


_PLATAFORMAS = (
    (r"playstation ?5|\bps5\b", "PS5", "ps"),
    (r"playstation ?4|\bps4\b", "PS4", "ps"),
    (r"playstation ?3|\bps3\b", "PS3", "ps"),
    (r"playstation ?2|\bps2\b", "PS2", "ps"),
    (r"ps ?vita", "PS Vita", "ps"),
    (r"\bpsp\b", "PSP", "ps"),
    (r"xbox series", "Xbox Series", "xbox"),
    (r"xbox ?one", "Xbox One", "xbox"),
    (r"xbox ?360", "Xbox 360", "xbox"),
    (r"nintendo switch|\bswitch\b", "Switch", "nintendo"),
    (r"\b3ds\b", "3DS", "nintendo"),
    (r"nintendo ds\b", "DS", "nintendo"),
    (r"wii ?u\b", "Wii U", "nintendo"),
    (r"\bwii\b", "Wii", "nintendo"),
    (r"\bpc\b|\bmac\b", "PC", "pc"),
)


def _filtro_plataforma(titulo: str | None) -> tuple[str, str] | None:
    """Selo de plataforma lido do título; só aparece quando há exatamente uma."""
    achadas = [
        (nome, familia)
        for padrao, nome, familia in _PLATAFORMAS
        if re.search(padrao, titulo or "", re.IGNORECASE)
    ]
    return achadas[0] if len(achadas) == 1 else None


def criar_templates() -> Jinja2Templates:
    """Instancia o motor Jinja2 com filtros de formatação em português."""
    templates = Jinja2Templates(directory=str(DIR_TEMPLATES))
    templates.env.filters["plataforma"] = _filtro_plataforma
    templates.env.filters["preco_usd"] = _filtro_preco_usd
    templates.env.filters["nota_fmt"] = _filtro_nota
    templates.env.filters["inteiro_fmt"] = _filtro_inteiro
    templates.env.filters["resumo"] = _filtro_resumo
    templates.env.globals["link_jogo"] = link_jogo
    return templates


templates = criar_templates()


def obter_estado(request: Request) -> EstadoWeb:
    """Recupera o ``EstadoWeb`` anexado ao objeto ``app.state``."""
    return request.app.state.web


def coletar_caminhos_rotas(rotas: Any, prefixo: str = "") -> set[str]:
    """Extrai todos os caminhos registrados, inclusive dentro de ``_IncludedRouter``."""
    caminhos: set[str] = set()
    for rota in rotas:
        caminho = getattr(rota, "path", None)
        if isinstance(caminho, str):
            caminhos.add(f"{prefixo}{caminho}")
        original = getattr(rota, "original_router", None)
        if original is not None:
            ctx = getattr(rota, "include_context", None)
            sub_prefixo = f"{prefixo}{getattr(ctx, 'prefix', '') or ''}"
            caminhos.update(coletar_caminhos_rotas(original.routes, sub_prefixo))
        elif hasattr(rota, "routes") and not hasattr(rota, "app"):
            caminhos.update(coletar_caminhos_rotas(rota.routes, prefixo))
    return caminhos


def links_navegacao(request: Request) -> list[dict[str, str]]:
    """Monta os links do menu secundário conforme as rotas registradas no app."""
    caminhos = coletar_caminhos_rotas(request.app.routes)
    atual = request.url.path

    itens: list[dict[str, str]] = [
        {"titulo": "Populares", "href": "/", "ativo": "1" if atual == "/" else ""},
        {"titulo": "Buscar", "href": "/buscar", "ativo": "1" if atual.startswith("/buscar") else ""},
    ]

    opcionais = (
        ("Comparar", "/comparar"),
        ("Métricas", "/metricas"),
        ("Experimentos", "/experimentos"),
        ("ANN", "/ann"),
    )
    for titulo, prefixo in opcionais:
        if any(p == prefixo or p.startswith(f"{prefixo}/") for p in caminhos):
            href = prefixo if prefixo in caminhos else f"{prefixo}/val_00000"
            itens.append(
                {
                    "titulo": titulo,
                    "href": href,
                    "ativo": "1" if atual.startswith(prefixo) else "",
                }
            )
    return itens


def contexto_base(
    request: Request,
    *,
    titulo_pagina: str,
    consulta: str = "",
    metodo_selecionado: str | None = None,
    motor_em_uso_falso: bool | None = None,
) -> dict[str, Any]:
    """Monta o contexto comum consumido por ``base.html`` e demais templates."""
    estado = obter_estado(request)
    motores = estado.motores.listar_motores()
    metodo_ativo = metodo_selecionado or estado.motores.motor_padrao()

    if motor_em_uso_falso is None:
        motor_em_uso_falso = estado.motores.usando_motor_falso

    exibir_dados_teste = bool(estado.catalogo.dados_sinteticos or motor_em_uso_falso)

    return {
        "request": request,
        "titulo_pagina": titulo_pagina,
        "consulta": consulta,
        "metodo_selecionado": metodo_ativo,
        "motores": motores,
        "navegacao": links_navegacao(request),
        "dados_sinteticos": estado.catalogo.dados_sinteticos,
        "usando_motor_falso": motor_em_uso_falso,
        "exibir_dados_teste": exibir_dados_teste,
        "popularidade_real": estado.catalogo.popularidade_real_disponivel,
        "total_jogos": estado.catalogo.total_jogos,
        "origem_dados": estado.catalogo.origem_dados,
    }
