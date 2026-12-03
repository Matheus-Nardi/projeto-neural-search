"""Ponto de entrada da aplicação web FastAPI (loja, busca e rotas plugáveis)."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

import src.web.rotas as pacote_rotas
from src.contratos import RegistroBuscadores
from src.web.dados import carregar_leitor_segmentos, carregar_repositorio_catalogo
from src.web.dependencias import DIR_STATIC, EstadoWeb
from src.web.motores import carregar_motores
from src.web.reviews import carregar_indices_com_reviews, construir_na_subida

logger = logging.getLogger(__name__)


def incluir_rotas_automaticas(app: FastAPI) -> list[str]:
    """Descobre módulos em ``src/web/rotas/`` e registra seus ``router`` no app."""
    incluidos: list[str] = []
    nomes = sorted(
        info.name
        for info in pkgutil.iter_modules(pacote_rotas.__path__)
        if not info.name.startswith("_")
    )
    for nome in nomes:
        caminho_mod = f"src.web.rotas.{nome}"
        try:
            mod = importlib.import_module(caminho_mod)
        except Exception:
            logger.exception("Erro ao importar módulo de rotas %s.", caminho_mod)
            continue

        router = getattr(mod, "router", None)
        if router is None:
            logger.warning("Módulo %s não expõe 'router'; ignorado.", caminho_mod)
            continue

        app.include_router(router)
        incluidos.append(nome)
    return incluidos


def criar_app(
    dir_artefatos: Path | None = None,
    *,
    registro: RegistroBuscadores | None = None,
    carregar_modulos_busca: bool = True,
) -> FastAPI:
    """Constrói a instância ``FastAPI`` configurada para produção ou testes."""

    def _inicializar_estado(aplicacao: FastAPI) -> None:
        catalogo = carregar_repositorio_catalogo(dir_artefatos)
        segmentos = carregar_leitor_segmentos(dir_artefatos)
        motores = carregar_motores(
            dir_artefatos,
            registro=registro,
            carregar_modulos_busca=carregar_modulos_busca,
            repositorio_catalogo=catalogo,
        )
        aplicacao.state.web = EstadoWeb(
            dir_artefatos=dir_artefatos,
            catalogo=catalogo,
            motores=motores,
            segmentos=segmentos,
            com_reviews=carregar_indices_com_reviews(dir_artefatos),
        )

    @asynccontextmanager
    async def lifespan(aplicacao: FastAPI) -> AsyncIterator[None]:
        if getattr(aplicacao.state, "web", None) is None:
            _inicializar_estado(aplicacao)
        # Só quando o servidor sobe de fato: importar o módulo não deve construir índices
        construir_na_subida(aplicacao.state.web.com_reviews)
        yield

    app = FastAPI(
        title="Amazontins — Demo de Busca Neural em Jogos",
        description="Interface web acadêmica para demonstração de motores de busca em jogos.",
        lifespan=lifespan,
    )

    if DIR_STATIC.exists():
        app.mount("/static", StaticFiles(directory=str(DIR_STATIC)), name="static")

    incluir_rotas_automaticas(app)
    # Também pré-inicializa o estado para clientes que não executam lifespan explicitamente
    _inicializar_estado(app)
    return app


app = criar_app()
