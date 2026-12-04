"""Descoberta e carregamento dos motores de busca (reais ou fallback de demonstração)."""

from __future__ import annotations

import importlib
import logging
import pkgutil
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import src.busca as pacote_busca
from src.contratos import REGISTRO, RegistroBuscadores, Resultado
from src.web.dados import (
    RepositorioCatalogo,
    gerar_fixtures_em_memoria,
    normalizar_item_catalogo,
)

logger = logging.getLogger(__name__)

# Ordem preferencial para descoberta e exibição na interface web
ORDEM_MOTORES = ("bm25", "hibrido", "neural", "tfidf", "popularidade")

ROTULOS_MOTORES: dict[str, str] = {
    "bm25": "BM25 (lexical)",
    "tfidf": "TF-IDF (lexical)",
    "popularidade": "Popularidade (treino)",
    "neural": "Neural (embeddings)",
    "hibrido": "Híbrido (RRF)",
    "demo_falso": "Demo (dados de teste)",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def rotulo_motor(nome: str) -> str:
    """Devolve um rótulo legível para o nome técnico de um motor."""
    return ROTULOS_MOTORES.get(nome, nome.replace("_", " ").title())


class MotorFalso:
    """Buscador de fallback sobre os fixtures sintéticos quando não há motor real.

    Implementa o protocolo ``Buscador`` (``nome`` e ``buscar(consulta, k)``)
    sem gravar arquivos nem exigir índices pré-construídos.
    """

    nome: str = "demo_falso"

    def __init__(self, itens_fixtures: dict[str, dict[str, Any]]) -> None:
        self.itens_fixtures = itens_fixtures
        self._ordenados = sorted(
            itens_fixtures.values(),
            key=lambda item: (-item["n_reviews_treino"], item["parent_asin"]),
        )

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        limite = max(0, int(k))
        if limite == 0:
            return []

        tokens = set(_TOKEN_RE.findall(consulta.lower()))
        pontuados: list[tuple[float, int, str]] = []

        for item in self._ordenados:
            titulo_tokens = set(_TOKEN_RE.findall(item["titulo"].lower()))
            texto_tokens = set(_TOKEN_RE.findall(item["texto"].lower()))

            if tokens:
                acertos_titulo = len(tokens & titulo_tokens)
                acertos_texto = len(tokens & texto_tokens)
                relevancia = 3.0 * acertos_titulo + 1.0 * acertos_texto
            else:
                relevancia = 0.0

            bonus_pop = min(0.5, item["n_reviews_treino"] / 1000.0)
            score = round(relevancia + bonus_pop, 6)
            pontuados.append((score, item["n_reviews_treino"], item["parent_asin"]))

        pontuados.sort(key=lambda tupla: (-tupla[0], -tupla[1], tupla[2]))

        resultados: list[Resultado] = []
        for pos, (score, _, asin) in enumerate(pontuados[:limite], start=1):
            resultados.append(Resultado(parent_asin=asin, posicao=pos, score=score))
        return resultados


@dataclass
class GerenciadorMotores:
    """Agrupa o registro de motores e metadados de fallback da aplicação web."""

    registro: RegistroBuscadores
    motores_falsos: set[str] = field(default_factory=set)
    catalogo_falso: dict[str, dict[str, Any]] = field(default_factory=dict)
    erros_carregamento: dict[str, str] = field(default_factory=dict)

    @property
    def usando_motor_falso(self) -> bool:
        """Indica se todos os motores disponíveis vêm do fallback de teste."""
        nomes = self.registro.listar()
        return bool(nomes) and all(n in self.motores_falsos for n in nomes)

    def eh_motor_falso(self, nome: str) -> bool:
        return nome in self.motores_falsos

    def listar_motores(self) -> list[dict[str, Any]]:
        """Lista os motores disponíveis na ordem de prioridade da interface."""
        nomes_presentes = set(self.registro.listar())
        ordenados = [n for n in ORDEM_MOTORES if n in nomes_presentes]
        extras = sorted(nomes_presentes - set(ordenados))
        todos = ordenados + extras
        return [
            {
                "nome": nome,
                "rotulo": rotulo_motor(nome),
                "falso": self.eh_motor_falso(nome),
            }
            for nome in todos
        ]

    def motor_padrao(self) -> str:
        """Abre no neural (o recomendado no estudo); sem ele, no primeiro da lista."""
        nomes = [str(m["nome"]) for m in self.listar_motores()]
        if not nomes:
            return "demo_falso"
        return "neural" if "neural" in nomes else nomes[0]


def _descobrir_modulos_busca() -> list[str]:
    """Descobre módulos em ``src/busca/`` respeitando a ordem canônica primeiro."""
    encontrados = {
        info.name
        for info in pkgutil.iter_modules(pacote_busca.__path__)
        if not info.name.startswith("_")
    }
    ordenados = [nome for nome in ORDEM_MOTORES if nome in encontrados]
    extras = sorted(encontrados - set(ordenados))
    return ordenados + extras


def carregar_motores(
    dir_artefatos: Path | None = None,
    *,
    registro: RegistroBuscadores | None = None,
    carregar_modulos_busca: bool = True,
    repositorio_catalogo: RepositorioCatalogo | None = None,
) -> GerenciadorMotores:
    """Registra os módulos disponíveis em ``src/busca/`` sem quebrar em falhas.

    Cada módulo ``src/busca/<nome>.py`` deve expor ``registrar(dir_artefatos)``.
    Se nenhum motor real ficar disponível ao fim da descoberta, ativa o
    ``MotorFalso`` sobre os fixtures sintéticos e marca esse estado no gerente.
    """
    reg = registro if registro is not None else REGISTRO
    erros: dict[str, str] = {}

    if carregar_modulos_busca:
        for nome_mod in _descobrir_modulos_busca():
            caminho_mod = f"src.busca.{nome_mod}"
            try:
                mod = importlib.import_module(caminho_mod)
            except Exception as exc:
                logger.exception("Falha ao importar módulo de busca %s.", caminho_mod)
                erros[nome_mod] = str(exc)
                continue

            fn_registrar = getattr(mod, "registrar", None)
            if not callable(fn_registrar):
                continue

            try:
                fn_registrar(dir_artefatos)
            except Exception as exc:
                logger.exception(
                    "Falha ao registrar motor %s com dir_artefatos=%s.",
                    caminho_mod,
                    dir_artefatos,
                )
                erros[nome_mod] = str(exc)

    motores_falsos: set[str] = set()
    catalogo_falso: dict[str, dict[str, Any]] = {}

    if len(reg) == 0:
        logger.warning(
            "Nenhum motor real disponível em src/busca/; ativando motor de demonstração sobre fixtures."
        )
        if repositorio_catalogo is not None and repositorio_catalogo.dados_sinteticos:
            catalogo_falso = dict(repositorio_catalogo.itens_por_asin)
        else:
            df_cat, _ = gerar_fixtures_em_memoria()
            catalogo_falso = {
                str(reg_linha["parent_asin"]): normalizar_item_catalogo(reg_linha)
                for reg_linha in df_cat.to_dict(orient="records")
            }

        motor_falso = MotorFalso(catalogo_falso)
        reg.registrar(motor_falso, substituir=True)
        motores_falsos.add(motor_falso.nome)

    return GerenciadorMotores(
        registro=reg,
        motores_falsos=motores_falsos,
        catalogo_falso=catalogo_falso,
        erros_carregamento=erros,
    )
