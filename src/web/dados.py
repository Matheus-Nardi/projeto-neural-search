"""Carregamento somente leitura do catálogo e da popularidade para a interface web."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config

logger = logging.getLogger(__name__)

_ROTULOS_PARTE: dict[str, str] = {
    "titulo": "Título",
    "features": "Features",
    "descricao": "Descrição",
    "review": "Review",
}
_COLUNAS_SEGMENTOS = [
    "parent_asin",
    "ordem",
    "parte",
    "texto",
    "nota",
    "helpful_vote",
    "timestamp",
    "cortada",
]

_COLUNAS_CATALOGO = [
    "parent_asin",
    "titulo",
    "texto",
    "imagem",
    "preco",
    "nota_media_treino",
    "n_reviews_treino",
]


def eh_asin_sintetico(parent_asin: str) -> bool:
    """Identifica o prefixo adotado pelos fixtures sintéticos (``B00GAME...``)."""
    return str(parent_asin).startswith("B00GAME")


def _limpar_opcional(valor: Any) -> Any:
    """Converte NaN/NA do pandas em ``None``."""
    if valor is None:
        return None
    try:
        if pd.isna(valor):
            return None
    except TypeError:
        pass
    return valor


def normalizar_item_catalogo(registro: dict[str, Any]) -> dict[str, Any]:
    """Padroniza tipos e campos opcionais de um item do catálogo para o template."""
    asin = str(registro["parent_asin"])
    titulo_bruto = _limpar_opcional(registro.get("titulo"))
    titulo = str(titulo_bruto).strip() if titulo_bruto else ""
    if not titulo:
        titulo = f"Jogo {asin} (sem título)"

    texto_bruto = _limpar_opcional(registro.get("texto"))
    texto = str(texto_bruto).strip() if texto_bruto else ""

    imagem_bruta = _limpar_opcional(registro.get("imagem"))
    imagem = str(imagem_bruta).strip() if imagem_bruta else None
    if imagem == "":
        imagem = None

    preco_bruto = _limpar_opcional(registro.get("preco"))
    preco = float(preco_bruto) if preco_bruto is not None else None

    nota_bruta = _limpar_opcional(registro.get("nota_media_treino"))
    nota_media = float(nota_bruta) if nota_bruta is not None else None

    n_reviews_bruto = _limpar_opcional(registro.get("n_reviews_treino"))
    n_reviews = int(n_reviews_bruto) if n_reviews_bruto is not None else 0

    return {
        "parent_asin": asin,
        "titulo": titulo,
        "texto": texto,
        "imagem": imagem,
        "preco": preco,
        "nota_media_treino": nota_media,
        "n_reviews_treino": n_reviews,
        "categoria_suspeita": False,
        "motivo_suspeito": None,
        "origem_suspeito": None,
    }


def gerar_fixtures_em_memoria(n_jogos: int = 50, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gera catálogo e popularidade sintéticos em memória (sem gravar em disco)."""
    try:
        from tests.fixtures.gerar import _gerar_catalogo, _gerar_popularidade

        rng = np.random.default_rng(seed)
        df_cat = _gerar_catalogo(n_jogos, rng)
        df_pop = _gerar_popularidade(df_cat)
        return df_cat, df_pop
    except ImportError:
        # Fallback mínimo caso a pasta tests/ não esteja empacotada (ex.: Docker enxuto)
        linhas_cat = [
            {
                "parent_asin": f"B00GAME{i:03d}",
                "titulo": f"Chronicle Demo Game {i + 1}",
                "texto": f"Chronicle Demo Game {i + 1}. Single player adventure and RPG mechanics.",
                "imagem": None,
                "preco": None if i % 4 == 0 else round(19.99 + i * 2.5, 2),
                "nota_media_treino": 4.5 if i < 8 else None,
                "n_reviews_treino": max(0, (10 - i) * 12) if i < 8 else 0,
            }
            for i in range(10)
        ]
        df_cat = pd.DataFrame(linhas_cat)
        conhecidos = df_cat[df_cat["n_reviews_treino"] > 0].sort_values(
            by=["n_reviews_treino", "parent_asin"], ascending=[False, True]
        )
        df_pop = pd.DataFrame(
            {
                "parent_asin": conhecidos["parent_asin"].astype(str),
                "n_treino": conhecidos["n_reviews_treino"].astype("int64"),
                "posicao": np.arange(1, len(conhecidos) + 1, dtype="int64"),
            }
        )
        return df_cat, df_pop


@dataclass
class RepositorioCatalogo:
    """Índice em memória do catálogo e ranking de popularidade (somente leitura)."""

    itens_por_asin: dict[str, dict[str, Any]]
    ordem_popularidade: list[tuple[str, int, int]]  # (parent_asin, posicao, n_treino)
    dados_sinteticos: bool
    popularidade_real_disponivel: bool
    origem_dados: str
    suspeitos_por_asin: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def total_jogos(self) -> int:
        return len(self.itens_por_asin)

    def obter_item(self, parent_asin: str) -> dict[str, Any] | None:
        return self.itens_por_asin.get(str(parent_asin))

    def obter_populares(self, limite: int = 24, deslocamento: int = 0) -> list[dict[str, Any]]:
        """Devolve os jogos mais populares com posição e contagem no treino."""
        trecho = self.ordem_popularidade[deslocamento : deslocamento + limite]
        saida: list[dict[str, Any]] = []
        for asin, pos, n_treino in trecho:
            item = self.itens_por_asin.get(asin)
            if item is None:
                continue
            copia = dict(item)
            copia["posicao_pop"] = pos
            copia["n_treino"] = n_treino
            saida.append(copia)
        return saida


def _carregar_suspeitos(raiz: Path) -> dict[str, dict[str, str]]:
    """Lê ``itens_suspeitos.parquet`` em modo somente leitura, se existir."""
    caminho = raiz / "itens_suspeitos.parquet"
    if not caminho.exists():
        return {}
    try:
        df_susp = pd.read_parquet(caminho, columns=["parent_asin", "motivo", "origem"])
    except Exception:
        logger.warning(
            "Não foi possível ler %s; exibindo catálogo sem marcação de suspeitos.",
            caminho,
            exc_info=True,
        )
        return {}

    mapa: dict[str, dict[str, str]] = {}
    for asin, motivo, origem in zip(
        df_susp["parent_asin"],
        df_susp["motivo"],
        df_susp["origem"],
    ):
        asin_str = str(asin).strip()
        if not asin_str:
            continue
        mapa[asin_str] = {
            "motivo": str(motivo).strip() if motivo is not None else "",
            "origem": str(origem).strip() if origem is not None else "",
        }
    return mapa


def _indexar_catalogo(
    df_cat: pd.DataFrame,
    suspeitos_por_asin: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Indexa as linhas do DataFrame de catálogo por ``parent_asin``."""
    suspeitos = suspeitos_por_asin or {}
    itens: dict[str, dict[str, Any]] = {}
    colunas = [c for c in _COLUNAS_CATALOGO if c in df_cat.columns]
    for row in df_cat[colunas].itertuples(index=False, name=None):
        reg = dict(zip(colunas, row))
        item = normalizar_item_catalogo(reg)
        info_susp = suspeitos.get(item["parent_asin"])
        if info_susp is not None:
            item["categoria_suspeita"] = True
            item["motivo_suspeito"] = info_susp["motivo"] or None
            item["origem_suspeito"] = info_susp["origem"] or None
        itens[item["parent_asin"]] = item
    return itens


def _extrair_ordem_pop(df_pop: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Extrai ``(parent_asin, posicao, n_treino)`` ordenado por posição."""
    ordenado = df_pop.sort_values("posicao", ascending=True)
    return [
        (str(asin), int(pos), int(n_treino))
        for asin, pos, n_treino in zip(
            ordenado["parent_asin"],
            ordenado["posicao"],
            ordenado["n_treino"],
        )
    ]


def carregar_repositorio_catalogo(dir_artefatos: Path | None = None) -> RepositorioCatalogo:
    """Lê ``catalogo.parquet`` e ``popularidade.parquet`` sem alterar arquivos em disco.

    Se os arquivos não existirem no diretório informado, gera dados sintéticos
    em memória para que a interface funcione sem gravar nada em ``config.ARTEFATOS``.
    """
    raiz = Path(dir_artefatos) if dir_artefatos is not None else config.ARTEFATOS
    caminho_cat = raiz / "catalogo.parquet"
    caminho_pop = raiz / "popularidade.parquet"

    if caminho_cat.exists():
        suspeitos = _carregar_suspeitos(raiz)
        df_cat = pd.read_parquet(caminho_cat, columns=_COLUNAS_CATALOGO)
        itens = _indexar_catalogo(df_cat, suspeitos)
        eh_sintetico = any(eh_asin_sintetico(asin) for asin in list(itens)[:20])

        if caminho_pop.exists():
            df_pop = pd.read_parquet(caminho_pop, columns=["parent_asin", "n_treino", "posicao"])
            ordem_pop = _extrair_ordem_pop(df_pop)
            pop_real = not eh_sintetico
            origem = str(raiz)
        else:
            logger.warning(
                "Arquivo popularidade.parquet não encontrado em %s; ordenando por n_reviews_treino.",
                raiz,
            )
            df_conhecidos = df_cat[df_cat["n_reviews_treino"] > 0].sort_values(
                by=["n_reviews_treino", "parent_asin"],
                ascending=[False, True],
            )
            ordem_pop = [
                (str(asin), idx, int(n_rev))
                for idx, (asin, n_rev) in enumerate(
                    zip(df_conhecidos["parent_asin"], df_conhecidos["n_reviews_treino"]),
                    start=1,
                )
            ]
            pop_real = False
            origem = f"{raiz} (sem popularidade.parquet)"

        return RepositorioCatalogo(
            itens_por_asin=itens,
            ordem_popularidade=ordem_pop,
            dados_sinteticos=eh_sintetico,
            popularidade_real_disponivel=pop_real,
            origem_dados=origem,
            suspeitos_por_asin=suspeitos,
        )

    logger.warning(
        "Catálogo não encontrado em %s; usando fixtures sintéticos em memória.",
        raiz,
    )
    df_cat, df_pop = gerar_fixtures_em_memoria()
    return RepositorioCatalogo(
        itens_por_asin=_indexar_catalogo(df_cat),
        ordem_popularidade=_extrair_ordem_pop(df_pop),
        dados_sinteticos=True,
        popularidade_real_disponivel=False,
        origem_dados="fixtures em memória",
    )


def _formatar_data_ms(ts_ms: int | None) -> str:
    """Converte timestamp em milissegundos UTC para ``DD/MM/AAAA``."""
    if ts_ms is None:
        return ""
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%d/%m/%Y")


class LeitorSegmentos:
    """Leitura sob demanda de ``com_reviews_uteis/segmentos.parquet`` por ``parent_asin``."""

    def __init__(self, caminho: Path | None) -> None:
        self.caminho = caminho
        self.disponivel = False
        if caminho is not None and caminho.exists():
            try:
                esquema = pq.read_schema(caminho)
                colunas = set(esquema.names)
                if all(c in colunas for c in _COLUNAS_SEGMENTOS):
                    self.disponivel = True
                else:
                    logger.warning(
                        "Arquivo %s sem todas as colunas esperadas; aba de comparação desativada.",
                        caminho,
                    )
            except Exception:
                logger.warning(
                    "Não foi possível abrir %s; aba de comparação desativada.",
                    caminho,
                    exc_info=True,
                )

    def obter_jogo(self, parent_asin: str) -> dict[str, Any] | None:
        """Carrega as partes indexadas de um jogo (sem e com reviews)."""
        if not self.disponivel or self.caminho is None:
            return None

        try:
            df = pd.read_parquet(
                self.caminho,
                columns=_COLUNAS_SEGMENTOS,
                filters=[("parent_asin", "==", str(parent_asin))],
            )
        except Exception:
            logger.warning(
                "Falha ao ler segmentos de %s em %s.",
                parent_asin,
                self.caminho,
                exc_info=True,
            )
            return None

        partes_sem: list[dict[str, Any]] = []
        reviews: list[dict[str, Any]] = []

        if not df.empty:
            df = df.sort_values("ordem", ascending=True, kind="mergesort")
            indice_review = 0
            for row in df.itertuples(index=False):
                parte = str(row.parte)
                texto = str(row.texto) if row.texto is not None else ""
                if not texto:
                    continue
                if parte == "review":
                    indice_review += 1
                    nota = _limpar_opcional(row.nota)
                    votos = _limpar_opcional(row.helpful_vote)
                    ts = _limpar_opcional(row.timestamp)
                    cortada = _limpar_opcional(row.cortada)
                    reviews.append(
                        {
                            "parte": "review",
                            "rotulo": f"Review #{indice_review}",
                            "texto": texto,
                            "nota": int(nota) if nota is not None else None,
                            "helpful_vote": int(votos) if votos is not None else 0,
                            "timestamp": int(ts) if ts is not None else None,
                            "data_fmt": _formatar_data_ms(int(ts)) if ts is not None else "",
                            "cortada": bool(cortada) if cortada is not None else False,
                        }
                    )
                else:
                    partes_sem.append(
                        {
                            "parte": parte,
                            "rotulo": _ROTULOS_PARTE.get(parte, parte.capitalize()),
                            "texto": texto,
                        }
                    )

        partes_com = [*partes_sem, *reviews]
        chars_sem = len(" ".join(p["texto"] for p in partes_sem))
        chars_com = len(" ".join(p["texto"] for p in partes_com))
        return {
            "partes_sem": partes_sem,
            "reviews": reviews,
            "chars_sem": chars_sem,
            "chars_com": chars_com,
            "diferenca_chars": chars_com - chars_sem,
            "n_reviews": len(reviews),
        }


def carregar_leitor_segmentos(dir_artefatos: Path | None = None) -> LeitorSegmentos:
    """Resolve ``<ARTEFATOS>/com_reviews_uteis/segmentos.parquet`` em modo somente leitura."""
    raiz = Path(dir_artefatos) if dir_artefatos is not None else config.ARTEFATOS
    return LeitorSegmentos(raiz / "com_reviews_uteis" / "segmentos.parquet")
