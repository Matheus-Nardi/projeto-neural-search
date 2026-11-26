"""CLI e orquestração da avaliação dos resultados de um split (T03).

Uso:
    python -m src.avaliacao.avaliar --split val
    python -m src.avaliacao.avaliar --split test
    PROJETO_ARTEFATOS=/tmp/fixtures python -m src.avaliacao.avaliar --split val
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src import config
from src.avaliacao.metricas import (
    N_BOOTSTRAP_PADRAO,
    SEED_PADRAO,
    IndiceDiversidadeTFIDF,
    avaliar_metodo,
    calcular_novidade_por_item,
    verificar_salvaguarda_sinteticos,
)
from src.contratos import ErroContrato, validar_dataframe, validar_parquet

SPLITS_VALIDOS: tuple[str, ...] = ("val", "test")


def descobrir_arquivos_resultados(
    dir_resultados: Path,
    split: str,
    metodos: list[str] | None = None,
) -> list[tuple[str, Path]]:
    """Encontra os arquivos ``{metodo}_{split}.parquet`` em ordem alfabética."""
    if not dir_resultados.exists():
        raise FileNotFoundError(
            f"Diretório de resultados não encontrado: {dir_resultados}"
        )

    sufixo = f"_{split}.parquet"
    encontrados: dict[str, Path] = {}
    for caminho in sorted(dir_resultados.glob(f"*{sufixo}")):
        if not caminho.is_file():
            continue
        metodo = caminho.name[: -len(sufixo)]
        if metodo:
            encontrados[metodo] = caminho

    if metodos is not None:
        selecionados: list[tuple[str, Path]] = []
        faltando = [m for m in metodos if m not in encontrados]
        if faltando:
            disponiveis = ", ".join(sorted(encontrados)) or "(nenhum)"
            raise FileNotFoundError(
                f"Método(s) não encontrado(s) para o split {split!r}: {faltando}. "
                f"Disponíveis: {disponiveis}."
            )
        for m in sorted(set(metodos)):
            selecionados.append((m, encontrados[m]))
        return selecionados

    if not encontrados:
        raise FileNotFoundError(
            f"Nenhum arquivo '*{sufixo}' encontrado em {dir_resultados}."
        )

    return sorted(encontrados.items(), key=lambda item: item[0])


def avaliar_split(
    split: str,
    *,
    dir_artefatos: Path | None = None,
    metodos: list[str] | None = None,
    ks: tuple[int, ...] = config.KS_AVALIACAO,
    n_bootstrap: int = N_BOOTSTRAP_PADRAO,
    seed: int = SEED_PADRAO,
    salvar: bool = True,
    sobrescrever: bool = False,
) -> pd.DataFrame:
    """Lê todos os resultados do ``split``, calcula métricas e grava ``metricas.parquet``.

    Por padrão, preserva no ``metricas.parquet`` as linhas de outros splits (e,
    quando ``metodos`` for especificado, as linhas de outros métodos do mesmo
    split). Use ``sobrescrever=True`` para reescrever o arquivo apenas com a
    execução atual.
    """
    if split not in SPLITS_VALIDOS:
        raise ValueError(
            f"Split inválido: {split!r}. Use um de {SPLITS_VALIDOS}."
        )

    raiz_artefatos = (
        Path(dir_artefatos).expanduser().resolve()
        if dir_artefatos is not None
        else config.obter_artefatos()
    )
    dir_resultados = raiz_artefatos / "resultados"

    catalogo = validar_parquet(raiz_artefatos / "catalogo.parquet", "catalogo")
    consultas = validar_parquet(
        raiz_artefatos / f"consultas_{split}.parquet", "consultas"
    )
    popularidade = validar_parquet(
        raiz_artefatos / "popularidade.parquet", "popularidade"
    )

    arquivos_metodos = descobrir_arquivos_resultados(
        dir_resultados, split, metodos=metodos
    )

    tabelas_para_salvaguarda: dict[str, pd.DataFrame] = {
        "catalogo": catalogo,
        f"consultas_{split}": consultas,
        "popularidade": popularidade,
    }
    resultados_por_metodo: list[tuple[str, pd.DataFrame]] = []
    for nome_metodo, caminho in arquivos_metodos:
        df_res = validar_parquet(caminho, "resultados")
        tabelas_para_salvaguarda[f"resultados/{caminho.name}"] = df_res
        resultados_por_metodo.append((nome_metodo, df_res))

    # Recusa imediatamente se houver IDs sintéticos no diretório oficial artefatos/
    verificar_salvaguarda_sinteticos(raiz_artefatos, tabelas_para_salvaguarda)

    # Pré-computa vetores TF-IDF e novidade uma única vez para todos os métodos
    indice_tfidf = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo)
    novidade_por_item = calcular_novidade_por_item(catalogo, popularidade)

    partes: list[pd.DataFrame] = []
    for nome_metodo, df_res in resultados_por_metodo:
        df_m = avaliar_metodo(
            nome_metodo,
            split,
            catalogo,
            consultas,
            popularidade,
            df_res,
            ks=ks,
            n_bootstrap=n_bootstrap,
            seed=seed,
            indice_tfidf=indice_tfidf,
            novidade_por_item=novidade_por_item,
        )
        partes.append(df_m)

    df_split = pd.concat(partes, ignore_index=True)
    df_split = df_split.sort_values(
        by=["split", "metodo", "segmento", "metrica", "k"],
        kind="mergesort",
    ).reset_index(drop=True)
    validar_dataframe(df_split, "metricas")

    if salvar:
        caminho_saida = raiz_artefatos / "metricas.parquet"
        df_final = df_split

        if not sobrescrever and caminho_saida.exists():
            try:
                df_existente = validar_parquet(caminho_saida, "metricas")
            except ErroContrato:
                df_existente = None

            if df_existente is not None and not df_existente.empty:
                if metodos is None:
                    manter = df_existente["split"] != split
                else:
                    metodos_eval = {m for m, _ in resultados_por_metodo}
                    manter = ~(
                        (df_existente["split"] == split)
                        & (df_existente["metodo"].isin(metodos_eval))
                    )
                restante = df_existente.loc[manter]
                if not restante.empty:
                    df_final = pd.concat([restante, df_split], ignore_index=True)
                    df_final = df_final.sort_values(
                        by=["split", "metodo", "segmento", "metrica", "k"],
                        kind="mergesort",
                    ).reset_index(drop=True)
                    validar_dataframe(df_final, "metricas")

        df_final.to_parquet(caminho_saida, index=False)

    return df_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Avalia todos os resultados de um split e grava metricas.parquet."
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=SPLITS_VALIDOS,
        help="Split a avaliar ('val' ou 'test').",
    )
    parser.add_argument(
        "--artefatos",
        type=Path,
        default=None,
        help="Diretório de artefatos (padrão: PROJETO_ARTEFATOS ou config.ARTEFATOS).",
    )
    parser.add_argument(
        "--metodos",
        nargs="+",
        default=None,
        help="Lista opcional de métodos específicos a avaliar.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=N_BOOTSTRAP_PADRAO,
        help=f"Número de reamostras no bootstrap (padrão: {N_BOOTSTRAP_PADRAO}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED_PADRAO,
        help=f"Semente fixa do bootstrap (padrão: {SEED_PADRAO}).",
    )
    parser.add_argument(
        "--sobrescrever",
        action="store_true",
        help="Substitui todo o metricas.parquet em vez de mesclar com outros splits.",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    df_metricas = avaliar_split(
        args.split,
        dir_artefatos=args.artefatos,
        metodos=args.metodos,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        salvar=True,
        sobrescrever=args.sobrescrever,
    )
    duracao = time.perf_counter() - t0

    raiz_artefatos = (
        args.artefatos.expanduser().resolve()
        if args.artefatos is not None
        else config.obter_artefatos()
    )
    metodos_avaliados = sorted(df_metricas["metodo"].unique().tolist())
    n_consultas = int(
        df_metricas.loc[df_metricas["segmento"] == "todos", "n_consultas"].iloc[0]
    )
    print(
        f"Avaliação concluída (split={args.split}, métodos={metodos_avaliados}, "
        f"consultas={n_consultas}, linhas={len(df_metricas)}, tempo={duracao:.2f}s)."
    )
    print(f"Salvo em: {raiz_artefatos / 'metricas.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
