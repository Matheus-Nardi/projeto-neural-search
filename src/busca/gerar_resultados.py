"""CLI para gerar arquivos ``resultados/{metodo}_{split}.parquet`` (T02).

Uso:
    python -m src.busca.gerar_resultados --metodo popularidade --split val
    python -m src.busca.gerar_resultados --metodo tfidf --split val
    python -m src.busca.gerar_resultados --metodo bm25 --split test
"""

from __future__ import annotations

import argparse
import importlib
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import config
from src.busca._comum import resolver_dir_artefatos
from src.contratos import (
    REGISTRO,
    Buscador,
    Resultado,
    validar_dataframe,
    validar_parquet,
)

SPLITS_VALIDOS: tuple[str, ...] = ("val", "test")
METODOS_LOCAIS: tuple[str, ...] = ("popularidade", "tfidf", "bm25")


@dataclass(frozen=True)
class ResumoGeracao:
    """Estatísticas de uma execução de geração de resultados."""

    metodo: str
    split: str
    caminho_saida: Path
    n_consultas: int
    n_linhas: int
    tempo_construcao_s: float
    tempo_busca_s: float
    tempo_total_s: float
    latencia_media_ms: float


def carregar_buscador(metodo: str, dir_artefatos: Path) -> Buscador:
    """Registra (se necessário) e devolve o ``Buscador`` correspondente a ``metodo``."""
    if metodo in METODOS_LOCAIS:
        modulo = importlib.import_module(f"src.busca.{metodo}")
        modulo.registrar(dir_artefatos)
        return REGISTRO.obter(metodo)

    if metodo in REGISTRO:
        return REGISTRO.obter(metodo)

    # Tenta importar dinamicamente src.busca.<metodo> (ex.: neural, hibrido)
    try:
        modulo = importlib.import_module(f"src.busca.{metodo}")
    except ModuleNotFoundError as exc:
        raise KeyError(
            f"Motor {metodo!r} não está registrado nem possui módulo src.busca.{metodo}."
        ) from exc

    if hasattr(modulo, "registrar"):
        modulo.registrar(dir_artefatos)
    return REGISTRO.obter(metodo)


def resultados_para_dataframe(
    query_ids: list[str],
    listas_resultados: list[list[Resultado]],
) -> pd.DataFrame:
    """Converte a saída de buscas por consulta em DataFrame no esquema ``resultados``."""
    col_qid: list[str] = []
    col_asin: list[str] = []
    col_pos: list[int] = []
    col_score: list[float] = []

    for qid, lista in zip(query_ids, listas_resultados, strict=True):
        for res in lista:
            col_qid.append(qid)
            col_asin.append(res.parent_asin)
            col_pos.append(int(res.posicao))
            col_score.append(float(res.score))

    if not col_qid:
        return pd.DataFrame(
            {
                "query_id": pd.Series(dtype="str"),
                "parent_asin": pd.Series(dtype="str"),
                "posicao": pd.Series(dtype="int64"),
                "score": pd.Series(dtype="float64"),
            }
        )

    return pd.DataFrame(
        {
            "query_id": col_qid,
            "parent_asin": col_asin,
            "posicao": pd.Series(col_pos, dtype="int64"),
            "score": pd.Series(col_score, dtype="float64"),
        }
    )


def gerar_resultados(
    metodo: str,
    split: str,
    *,
    dir_artefatos: Path | None = None,
    k: int = config.TOP_K_PADRAO,
    buscador: Buscador | None = None,
) -> ResumoGeracao:
    """Executa ``metodo`` nas consultas de ``split`` e grava o Parquet validado."""
    if split not in SPLITS_VALIDOS:
        raise ValueError(f"Split inválido: {split!r}. Use um de {SPLITS_VALIDOS}.")
    if k < 1 or k > config.TOP_K_PADRAO:
        raise ValueError(f"k deve estar entre 1 e {config.TOP_K_PADRAO}, recebido {k}.")

    t_total_inicio = time.perf_counter()
    pasta = resolver_dir_artefatos(dir_artefatos)

    consultas = validar_parquet(pasta / f"consultas_{split}.parquet", "consultas")
    query_ids = consultas["query_id"].astype(str).tolist()
    textos = consultas["texto"].astype(str).tolist()

    t_idx_inicio = time.perf_counter()
    motor = buscador if buscador is not None else carregar_buscador(metodo, pasta)
    tempo_construcao_s = float(
        getattr(motor, "tempo_construcao_s", time.perf_counter() - t_idx_inicio)
    )

    t_busca_inicio = time.perf_counter()
    if hasattr(motor, "buscar_lote"):
        listas = motor.buscar_lote(textos, k)
    else:
        listas = [motor.buscar(texto, k) for texto in textos]
    tempo_busca_s = time.perf_counter() - t_busca_inicio

    df_res = resultados_para_dataframe(query_ids, listas)
    validar_dataframe(df_res, "resultados")

    dir_resultados = pasta / "resultados"
    dir_resultados.mkdir(parents=True, exist_ok=True)
    caminho_saida = dir_resultados / f"{metodo}_{split}.parquet"
    df_res.to_parquet(caminho_saida, index=False)

    tempo_total_s = time.perf_counter() - t_total_inicio
    latencia_media_ms = (tempo_busca_s / len(textos) * 1000.0) if textos else 0.0

    return ResumoGeracao(
        metodo=metodo,
        split=split,
        caminho_saida=caminho_saida,
        n_consultas=len(textos),
        n_linhas=len(df_res),
        tempo_construcao_s=tempo_construcao_s,
        tempo_busca_s=tempo_busca_s,
        tempo_total_s=tempo_total_s,
        latencia_media_ms=latencia_media_ms,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera resultados top-K de um motor de busca para val ou test."
    )
    parser.add_argument(
        "--metodo",
        required=True,
        help="Nome do motor (ex.: popularidade, tfidf, bm25).",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=SPLITS_VALIDOS,
        help="Split de consultas ('val' ou 'test').",
    )
    parser.add_argument(
        "--artefatos",
        type=Path,
        default=None,
        help="Diretório de artefatos (padrão: PROJETO_ARTEFATOS ou config.ARTEFATOS).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=config.TOP_K_PADRAO,
        help=f"Quantidade máxima de itens por consulta (padrão: {config.TOP_K_PADRAO}).",
    )
    args = parser.parse_args(argv)

    resumo = gerar_resultados(
        args.metodo,
        args.split,
        dir_artefatos=args.artefatos,
        k=args.k,
    )
    print(
        f"[{resumo.metodo}/{resumo.split}] consultas={resumo.n_consultas}, "
        f"linhas={resumo.n_linhas}, construcao={resumo.tempo_construcao_s:.2f}s, "
        f"busca={resumo.tempo_busca_s:.2f}s ({resumo.latencia_media_ms:.3f} ms/consulta), "
        f"total={resumo.tempo_total_s:.2f}s -> {resumo.caminho_saida}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
