"""Contratos de dados e interface comum dos motores de busca.

Define:
- ``Resultado`` e o protocolo ``Buscador`` usados por avaliação e interface web;
- o registro de motores por nome;
- os esquemas de todos os artefatos (parquet e vetores ``.npy`` + IDs) e
  funções de validação.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd


class ErroContrato(ValueError):
    """Indica que um artefato ou objeto viola o contrato esperado."""


@dataclass(frozen=True)
class Resultado:
    """Um jogo retornado por um motor de busca para uma consulta."""

    parent_asin: str
    posicao: int
    score: float


@runtime_checkable
class Buscador(Protocol):
    """Interface comum que todo motor de busca deve implementar."""

    nome: str

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        """Retorna até ``k`` resultados ordenados por relevância."""
        ...


class RegistroBuscadores:
    """Catálogo em memória de motores de busca indexados por nome."""

    def __init__(self) -> None:
        self._motores: dict[str, Buscador] = {}

    def registrar(self, buscador: Buscador, *, substituir: bool = False) -> Buscador:
        """Registra um ``Buscador`` pelo atributo ``nome``."""
        if not isinstance(buscador, Buscador):
            raise ErroContrato(
                "O objeto informado não implementa o protocolo Buscador "
                "(precisa de 'nome' e método 'buscar(consulta, k)')."
            )
        nome = getattr(buscador, "nome", "")
        if not isinstance(nome, str) or not nome.strip():
            raise ErroContrato("O nome do buscador deve ser uma string não vazia.")
        if nome in self._motores and not substituir:
            raise ValueError(
                f"Já existe um buscador registrado com o nome {nome!r}. "
                "Use substituir=True para sobrescrever."
            )
        self._motores[nome] = buscador
        return buscador

    def obter(self, nome: str) -> Buscador:
        """Devolve o buscador registrado com ``nome`` ou levanta ``KeyError``."""
        if nome not in self._motores:
            disponiveis = ", ".join(sorted(self._motores)) or "(nenhum)"
            raise KeyError(
                f"Buscador {nome!r} não encontrado. Disponíveis: {disponiveis}."
            )
        return self._motores[nome]

    def listar(self) -> list[str]:
        """Retorna os nomes dos buscadores registrados, em ordem alfabética."""
        return sorted(self._motores)

    def todos(self) -> dict[str, Buscador]:
        """Retorna uma cópia do dicionário de buscadores registrados."""
        return dict(self._motores)

    def remover(self, nome: str) -> None:
        """Remove um buscador do registro, se existir."""
        self._motores.pop(nome, None)

    def limpar(self) -> None:
        """Remove todos os buscadores registrados."""
        self._motores.clear()

    def __contains__(self, nome: object) -> bool:
        return nome in self._motores

    def __len__(self) -> int:
        return len(self._motores)


# Instância padrão compartilhada entre módulos
REGISTRO = RegistroBuscadores()


def registrar_buscador(buscador: Buscador, *, substituir: bool = False) -> Buscador:
    """Atalho para registrar um motor no registro global."""
    return REGISTRO.registrar(buscador, substituir=substituir)


def obter_buscador(nome: str) -> Buscador:
    """Atalho para buscar um motor pelo nome no registro global."""
    return REGISTRO.obter(nome)


def listar_buscadores() -> list[str]:
    """Atalho para listar os nomes dos motores no registro global."""
    return REGISTRO.listar()


def remover_buscador(nome: str) -> None:
    """Atalho para remover um motor do registro global."""
    REGISTRO.remover(nome)


def limpar_registro() -> None:
    """Atalho para limpar o registro global (útil em testes)."""
    REGISTRO.limpar()


# ---------------------------------------------------------------------------
# Esquemas dos artefatos (conforme "Definições comuns" em docs/tarefas.md)
# ---------------------------------------------------------------------------

TipoColuna = Literal["str", "int", "float", "bool"]


@dataclass(frozen=True)
class Coluna:
    """Especificação de uma coluna de tabela Parquet."""

    nome: str
    tipo: TipoColuna
    anulavel: bool = False


@dataclass(frozen=True)
class EsquemaTabela:
    """Esquema de um arquivo Parquet do projeto."""

    nome: str
    colunas: tuple[Coluna, ...]
    chave_unica: str | None = None
    intervalos: dict[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )

    @property
    def nomes_colunas(self) -> tuple[str, ...]:
        return tuple(c.nome for c in self.colunas)


@dataclass(frozen=True)
class EsquemaVetores:
    """Esquema dos arquivos de vetores (matriz ``.npy`` + ``_ids.parquet``)."""

    dtype: str = "float32"
    dimensoes: int = 2
    coluna_id: str = "id"


ESQUEMA_VETORES = EsquemaVetores()

ESQUEMAS: dict[str, EsquemaTabela] = {
    "catalogo": EsquemaTabela(
        nome="catalogo",
        colunas=(
            Coluna("parent_asin", "str"),
            Coluna("titulo", "str"),
            Coluna("texto", "str"),
            Coluna("imagem", "str", anulavel=True),
            Coluna("preco", "float", anulavel=True),
            Coluna("nota_media_treino", "float", anulavel=True),
            Coluna("n_reviews_treino", "int"),
        ),
        chave_unica="parent_asin",
        intervalos={"n_reviews_treino": (0, None)},
    ),
    "consultas": EsquemaTabela(
        nome="consultas",
        colunas=(
            Coluna("query_id", "str"),
            Coluna("texto", "str"),
            Coluna("parent_asin", "str"),
            Coluna("nota", "int"),
            Coluna("timestamp", "int"),
            Coluna("item_novo", "bool"),
            Coluna("cita_titulo", "bool"),
        ),
        chave_unica="query_id",
        intervalos={"nota": (1, 5)},
    ),
    "popularidade": EsquemaTabela(
        nome="popularidade",
        colunas=(
            Coluna("parent_asin", "str"),
            Coluna("n_treino", "int"),
            Coluna("posicao", "int"),
        ),
        chave_unica="parent_asin",
        intervalos={"n_treino": (0, None), "posicao": (1, None)},
    ),
    "resultados": EsquemaTabela(
        nome="resultados",
        colunas=(
            Coluna("query_id", "str"),
            Coluna("parent_asin", "str"),
            Coluna("posicao", "int"),
            Coluna("score", "float"),
        ),
        intervalos={"posicao": (1, 100)},
    ),
    "vetores_ids": EsquemaTabela(
        nome="vetores_ids",
        colunas=(Coluna("id", "str"),),
        chave_unica="id",
    ),
    "metricas": EsquemaTabela(
        nome="metricas",
        colunas=(
            Coluna("metodo", "str"),
            Coluna("split", "str"),
            Coluna("segmento", "str"),
            Coluna("metrica", "str"),
            Coluna("k", "int"),
            Coluna("valor", "float"),
            Coluna("n_consultas", "int"),
            Coluna("ic_inf", "float", anulavel=True),
            Coluna("ic_sup", "float", anulavel=True),
        ),
        intervalos={"k": (1, None), "n_consultas": (0, None)},
    ),
    "ann": EsquemaTabela(
        nome="ann",
        colunas=(
            Coluna("modelo", "str"),
            Coluna("indice", "str"),
            Coluna("parametro", "str", anulavel=True),
            Coluna("valor_parametro", "float", anulavel=True),
            Coluna("k", "int"),
            Coluna("ann_recall", "float"),
            Coluna("latencia_p50_ms", "float"),
            Coluna("latencia_p95_ms", "float"),
            Coluna("construcao_s", "float"),
            Coluna("tamanho_mb", "float"),
        ),
        intervalos={
            "k": (1, None),
            "ann_recall": (0.0, 1.0),
            "latencia_p50_ms": (0.0, None),
            "latencia_p95_ms": (0.0, None),
            "construcao_s": (0.0, None),
            "tamanho_mb": (0.0, None),
        },
    ),
}


def _tipo_compativel(serie: pd.Series, tipo: TipoColuna, anulavel: bool) -> bool:
    """Verifica se o dtype e os valores não nulos da série respeitam ``tipo``."""
    nao_nulos = serie.dropna()
    if nao_nulos.empty:
        # Coluna vazia ou só com nulos: aceita se o dtype não conflitar ou se for anulável
        if anulavel or len(serie) == 0:
            return True

    dtype = serie.dtype
    if tipo == "bool":
        if pd.api.types.is_bool_dtype(dtype):
            return True
        return dtype == object and all(isinstance(v, (bool, np.bool_)) for v in nao_nulos)

    if tipo == "int":
        return pd.api.types.is_integer_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)

    if tipo == "float":
        if pd.api.types.is_bool_dtype(dtype):
            return False
        return pd.api.types.is_float_dtype(dtype) or pd.api.types.is_integer_dtype(dtype)

    if tipo == "str":
        if pd.api.types.is_string_dtype(dtype):
            # Em pandas, dtype object pode passar em is_string_dtype se só houver str/None;
            # conferir valores garante que ints/listas misturados sejam rejeitados.
            if dtype == object:
                return all(isinstance(v, str) for v in nao_nulos)
            return True
        if dtype == object:
            return all(isinstance(v, str) for v in nao_nulos)
        return False

    return False


def validar_dataframe(
    df: pd.DataFrame,
    nome_esquema: str,
    *,
    permitir_extras: bool = False,
) -> None:
    """Valida um DataFrame contra um esquema registrado em ``ESQUEMAS``.

    Levanta ``ErroContrato`` listando todas as violações encontradas.
    """
    if nome_esquema not in ESQUEMAS:
        disponiveis = ", ".join(sorted(ESQUEMAS))
        raise KeyError(
            f"Esquema {nome_esquema!r} desconhecido. Disponíveis: {disponiveis}."
        )

    esquema = ESQUEMAS[nome_esquema]
    erros: list[str] = []

    esperadas = set(esquema.nomes_colunas)
    presentes = set(df.columns)

    faltando = [c for c in esquema.nomes_colunas if c not in presentes]
    if faltando:
        erros.append(f"Colunas faltando: {faltando}.")

    if not permitir_extras:
        extras = sorted(presentes - esperadas)
        if extras:
            erros.append(f"Colunas extras não previstas: {extras}.")

    for col in esquema.colunas:
        if col.nome not in df.columns:
            continue
        serie = df[col.nome]

        if not col.anulavel and serie.isna().any():
            n_nulos = int(serie.isna().sum())
            erros.append(f"Coluna {col.nome!r} não aceita nulos ({n_nulos} encontrado(s)).")

        if not _tipo_compativel(serie, col.tipo, col.anulavel):
            erros.append(
                f"Coluna {col.nome!r} tem dtype {serie.dtype!r}, esperado {col.tipo!r}."
            )

    if esquema.chave_unica and esquema.chave_unica in df.columns:
        duplicados = int(df[esquema.chave_unica].duplicated().sum())
        if duplicados:
            erros.append(
                f"Coluna {esquema.chave_unica!r} possui {duplicados} valor(es) duplicado(s)."
            )

    for nome_col, (minimo, maximo) in esquema.intervalos.items():
        if nome_col not in df.columns:
            continue
        serie = df[nome_col].dropna()
        if serie.empty or not pd.api.types.is_numeric_dtype(serie.dtype) or pd.api.types.is_bool_dtype(serie.dtype):
            continue
        if minimo is not None and (serie < minimo).any():
            erros.append(
                f"Coluna {nome_col!r} tem valor abaixo do mínimo permitido ({minimo})."
            )
        if maximo is not None and (serie > maximo).any():
            erros.append(
                f"Coluna {nome_col!r} tem valor acima do máximo permitido ({maximo})."
            )

    if erros:
        detalhes = "\n- ".join(erros)
        raise ErroContrato(f"Falha ao validar esquema {nome_esquema!r}:\n- {detalhes}")


def validar_parquet(
    caminho: str | Path,
    nome_esquema: str,
    *,
    permitir_extras: bool = False,
) -> pd.DataFrame:
    """Lê um arquivo Parquet, valida contra ``nome_esquema`` e retorna o DataFrame."""
    arquivo = Path(caminho)
    if not arquivo.exists():
        raise FileNotFoundError(f"Arquivo Parquet não encontrado: {arquivo}")
    df = pd.read_parquet(arquivo)
    validar_dataframe(df, nome_esquema, permitir_extras=permitir_extras)
    return df


def validar_vetores(
    matriz: np.ndarray | str | Path,
    ids: pd.DataFrame | str | Path,
) -> None:
    """Valida um par (matriz ``.npy`` float32, tabela ``_ids.parquet``).

    Confere tipo ``float32``, 2 dimensões, ausência de NaN/Inf, validade da tabela
    de IDs e correspondência exata no número de linhas.
    """
    arr = np.load(matriz) if isinstance(matriz, (str, Path)) else matriz
    df_ids = pd.read_parquet(ids) if isinstance(ids, (str, Path)) else ids

    erros: list[str] = []

    if not isinstance(arr, np.ndarray):
        erros.append(f"Esperado numpy.ndarray para vetores, recebido {type(arr).__name__}.")
    else:
        if arr.ndim != ESQUEMA_VETORES.dimensoes:
            erros.append(
                f"Matriz de vetores deve ter {ESQUEMA_VETORES.dimensoes} dimensões, "
                f"encontrado ndim={arr.ndim}."
            )
        if arr.dtype != np.dtype(ESQUEMA_VETORES.dtype):
            erros.append(
                f"Matriz de vetores deve ter dtype {ESQUEMA_VETORES.dtype!r}, "
                f"encontrado {str(arr.dtype)!r}."
            )
        if arr.ndim == 2 and arr.shape[1] == 0:
            erros.append("Matriz de vetores precisa ter dimensão de embedding > 0.")
        if arr.size > 0 and not np.isfinite(arr).all():
            erros.append("Matriz de vetores contém valores NaN ou infinitos.")

    try:
        validar_dataframe(df_ids, "vetores_ids")
    except ErroContrato as exc:
        erros.append(str(exc))

    if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[0] != len(df_ids):
        erros.append(
            f"Quantidade de linhas diverge: matriz tem {arr.shape[0]} linha(s), "
            f"mas a tabela de IDs tem {len(df_ids)}."
        )

    if erros:
        detalhes = "\n- ".join(erros)
        raise ErroContrato(f"Falha ao validar vetores:\n- {detalhes}")
