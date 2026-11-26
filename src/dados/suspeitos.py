"""Marcação de itens suspeitos no catálogo de jogos (T13).

Lê os metadados brutos em ``config.RAW`` (somente leitura), o catálogo em
``config.ARTEFATOS/catalogo.parquet`` (somente leitura) e a lista manual
versionada em ``src/dados/suspeitos_manuais.csv``, gravando apenas
``config.ARTEFATOS/itens_suspeitos.parquet`` com as colunas:

- ``parent_asin`` (str, único)
- ``motivo`` (str)
- ``origem`` (str: ``"regra"`` ou ``"manual"``)

Não altera nem regenera catálogo, consultas, popularidade ou resultados.

Uso via CLI:
    python -m src.dados.suspeitos
    python -m src.dados.suspeitos --relatorio-validacao
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

from src import config

ARQUIVO_MANUAIS_PADRAO: Path = Path(__file__).resolve().parent / "suspeitos_manuais.csv"
NOME_PARQUET_SAIDA: str = "itens_suspeitos.parquet"
ORIGENS_VALIDAS: frozenset[str] = frozenset({"regra", "manual"})

# Categorias de ``main_category`` claramente de outro tipo, confirmadas por
# inspeção de amostra com semente fixa (seed=42, registrada em docs/notas/T13.md).
# Exclui explicitamente Video Games, vazia/nula, Software, Toys & Games,
# Sports & Outdoors e demais categorias com alta proporção de jogos reais.
CATEGORIAS_SUSPEITAS: frozenset[str] = frozenset(
    {
        "Buy a Kindle",
        "Amazon Home",
        "Movies & TV",
        "Books",
        "Digital Music",
        "Cell Phones & Accessories",
        "Tools & Home Improvement",
        "All Beauty",
        "Health & Personal Care",
        "Automotive",
        "AMAZON FASHION",
        "Arts, Crafts & Sewing",
        "Camera & Photo",
        "Grocery",
        "Audible Audiobooks",
        "Pet Supplies",
        "Collectible Coins",
        "Appliances",
        "Car Electronics",
        "Gift Cards",
    }
)


@dataclass(frozen=True)
class ResumoSuspeitos:
    """Contagens resumidas da geração de ``itens_suspeitos.parquet``."""

    total_catalogo: int
    total_suspeitos: int
    por_regra: int
    por_manual: int
    manuais_fora_catalogo: int


def _resolver_meta_bruto(dir_raw: Path) -> Path:
    """Resolve ``meta_Video_Games.jsonl`` ou fallback ``.jsonl.gz``."""
    jsonl = dir_raw / "meta_Video_Games.jsonl"
    if jsonl.exists():
        return jsonl
    gz = dir_raw / "meta_Video_Games.jsonl.gz"
    if gz.exists():
        return gz
    raise FileNotFoundError(
        f"Arquivo de metadados não encontrado em {dir_raw}: "
        "esperado meta_Video_Games.jsonl ou meta_Video_Games.jsonl.gz"
    )


def carregar_suspeitos_manuais(caminho_csv: str | Path | None = None) -> pd.DataFrame:
    """Lê o CSV versionado de suspeitos manuais (``parent_asin``, ``motivo``)."""
    arquivo = Path(caminho_csv) if caminho_csv is not None else ARQUIVO_MANUAIS_PADRAO
    if not arquivo.exists():
        return pd.DataFrame(
            {
                "parent_asin": pd.Series([], dtype="string"),
                "motivo": pd.Series([], dtype="string"),
            }
        )

    linhas: list[tuple[str, str]] = []
    vistos: set[str] = set()
    with arquivo.open("r", encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames is None or not {"parent_asin", "motivo"}.issubset(
            set(leitor.fieldnames)
        ):
            raise ValueError(
                f"CSV de suspeitos manuais {arquivo} deve ter colunas 'parent_asin' e 'motivo'."
            )
        for row in leitor:
            asin = (row.get("parent_asin") or "").strip()
            motivo = (row.get("motivo") or "").strip()
            if not asin:
                continue
            if not motivo:
                raise ValueError(f"Motivo vazio para parent_asin={asin!r} em {arquivo}.")
            if asin in vistos:
                continue
            vistos.add(asin)
            linhas.append((asin, motivo))

    if not linhas:
        return pd.DataFrame(
            {
                "parent_asin": pd.Series([], dtype="string"),
                "motivo": pd.Series([], dtype="string"),
            }
        )

    return pd.DataFrame(
        {
            "parent_asin": pd.Series([a for a, _ in linhas], dtype="string"),
            "motivo": pd.Series([m for _, m in linhas], dtype="string"),
        }
    )


def validar_suspeitos(df: pd.DataFrame) -> None:
    """Valida esquema, nulidade, unicidade e valores de ``origem``."""
    esperadas = ["parent_asin", "motivo", "origem"]
    if list(df.columns) != esperadas:
        raise ValueError(f"Colunas inválidas: esperado {esperadas}, obtido {list(df.columns)}.")
    for col in esperadas:
        if df[col].isna().any():
            raise ValueError(f"Coluna {col!r} não aceita nulos.")
        if (df[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Coluna {col!r} não aceita strings vazias.")
    if df["parent_asin"].duplicated().any():
        dup = int(df["parent_asin"].duplicated().sum())
        raise ValueError(f"parent_asin duplicado em itens_suspeitos ({dup} ocorrência(s)).")
    invalidas = set(df["origem"].astype(str).unique()) - set(ORIGENS_VALIDAS)
    if invalidas:
        raise ValueError(f"Valores inválidos em 'origem': {sorted(invalidas)}.")


def gerar_itens_suspeitos(
    dir_raw: str | Path | None = None,
    dir_artefatos: str | Path | None = None,
    caminho_manuais: str | Path | None = None,
    *,
    categorias_suspeitas: Iterable[str] = CATEGORIAS_SUSPEITAS,
    memory_limit: str = config.DUCKDB_MEMORY_LIMIT,
) -> tuple[Path, pd.DataFrame, ResumoSuspeitos]:
    """Gera e valida ``itens_suspeitos.parquet`` em ``dir_artefatos``.

    Lê ``meta_Video_Games.jsonl`` (ou ``.jsonl.gz``) em ``dir_raw`` e
    ``catalogo.parquet`` em ``dir_artefatos`` sem modificar nenhum outro arquivo.
    Se um item for coberto tanto pela regra quanto pela lista manual, mantém um
    único registro com ``origem='manual'`` (motivo conferido manualmente).
    """
    raiz_raw = Path(dir_raw) if dir_raw is not None else config.RAW
    raiz_art = Path(dir_artefatos) if dir_artefatos is not None else config.ARTEFATOS
    raiz_art.mkdir(parents=True, exist_ok=True)

    arq_meta = _resolver_meta_bruto(raiz_raw)
    arq_catalogo = raiz_art / "catalogo.parquet"
    if not arq_catalogo.exists():
        raise FileNotFoundError(
            f"Catálogo não encontrado em {arq_catalogo}. Execute a T01 antes."
        )

    cats_ordenadas = sorted({c.strip() for c in categorias_suspeitas if c and c.strip()})

    with tempfile.TemporaryDirectory(prefix="t13_duckdb_") as dir_temp:
        con = duckdb.connect()
        try:
            con.execute(f"SET memory_limit='{memory_limit}'")
            con.execute(f"SET temp_directory='{Path(dir_temp).as_posix()}'")

            meta_sql = arq_meta.as_posix().replace("'", "''")
            cat_sql = arq_catalogo.as_posix().replace("'", "''")

            total_catalogo = int(
                con.execute(f"SELECT count(*) FROM read_parquet('{cat_sql}')").fetchone()[0]
            )
            asins_catalogo = set(
                con.execute(f"SELECT parent_asin FROM read_parquet('{cat_sql}')")
                .df()["parent_asin"]
                .astype(str)
                .tolist()
            )

            if cats_ordenadas:
                con.register(
                    "cats_alvo",
                    pd.DataFrame({"main_category": cats_ordenadas}),
                )
                df_regra = con.execute(
                    f"""
                    WITH meta_dedup AS (
                        SELECT
                            parent_asin,
                            trim(main_category) AS main_category
                        FROM read_json(
                            '{meta_sql}',
                            format='newline_delimited',
                            maximum_object_size=50000000,
                            columns={{'parent_asin': 'VARCHAR', 'main_category': 'VARCHAR'}}
                        )
                        WHERE parent_asin IS NOT NULL
                        QUALIFY row_number() OVER (PARTITION BY parent_asin ORDER BY parent_asin) = 1
                    )
                    SELECT
                        c.parent_asin,
                        'main_category=' || m.main_category AS motivo,
                        'regra' AS origem
                    FROM read_parquet('{cat_sql}') AS c
                    INNER JOIN meta_dedup AS m
                        ON c.parent_asin = m.parent_asin
                    INNER JOIN cats_alvo AS a
                        ON m.main_category = a.main_category
                    ORDER BY c.parent_asin ASC
                    """
                ).df()
            else:
                df_regra = pd.DataFrame(columns=["parent_asin", "motivo", "origem"])
        finally:
            con.close()

    df_manuais_bruto = carregar_suspeitos_manuais(caminho_manuais)
    manuais_validos: list[dict[str, str]] = []
    manuais_fora = 0
    for row in df_manuais_bruto.itertuples(index=False):
        asin = str(row.parent_asin)
        if asin not in asins_catalogo:
            manuais_fora += 1
            continue
        manuais_validos.append(
            {
                "parent_asin": asin,
                "motivo": str(row.motivo),
                "origem": "manual",
            }
        )

    # Um registro por item; em caso de sobreposição, prevalece a entrada manual.
    registros: dict[str, tuple[str, str]] = {}
    for row in df_regra.itertuples(index=False):
        registros[str(row.parent_asin)] = (str(row.motivo), "regra")
    for item in manuais_validos:
        registros[item["parent_asin"]] = (item["motivo"], "manual")

    asins_ordenados = sorted(registros)
    df_final = pd.DataFrame(
        {
            "parent_asin": pd.Series(asins_ordenados, dtype="string"),
            "motivo": pd.Series([registros[a][0] for a in asins_ordenados], dtype="string"),
            "origem": pd.Series([registros[a][1] for a in asins_ordenados], dtype="string"),
        }
    )
    validar_suspeitos(df_final)

    caminho_saida = raiz_art / NOME_PARQUET_SAIDA
    df_final.to_parquet(caminho_saida, index=False)

    resumo = ResumoSuspeitos(
        total_catalogo=total_catalogo,
        total_suspeitos=len(df_final),
        por_regra=int((df_final["origem"] == "regra").sum()),
        por_manual=int((df_final["origem"] == "manual").sum()),
        manuais_fora_catalogo=manuais_fora,
    )
    return caminho_saida, df_final, resumo


def contar_suspeitos_validacao(
    dir_artefatos: str | Path | None = None,
    metodos: Iterable[str] = ("popularidade", "tfidf", "bm25"),
) -> dict[str, object]:
    """Conta suspeitos no top 10 e top 100 da validação e no gabarito de ``val``."""
    raiz_art = Path(dir_artefatos) if dir_artefatos is not None else config.ARTEFATOS
    df_susp = pd.read_parquet(raiz_art / NOME_PARQUET_SAIDA)
    suspeitos = set(df_susp["parent_asin"].astype(str).tolist())

    df_val = pd.read_parquet(
        raiz_art / "consultas_val.parquet",
        columns=["query_id", "parent_asin"],
    )
    n_consultas_val = len(df_val)
    n_gabarito_suspeito = int(df_val["parent_asin"].astype(str).isin(suspeitos).sum())

    por_metodo: dict[str, dict[str, float | int]] = {}
    dir_res = raiz_art / "resultados"
    for metodo in metodos:
        arq = dir_res / f"{metodo}_val.parquet"
        if not arq.exists():
            continue
        df_res = pd.read_parquet(arq, columns=["query_id", "parent_asin", "posicao"])
        df_res["eh_suspeito"] = df_res["parent_asin"].astype(str).isin(suspeitos)

        top10 = df_res[df_res["posicao"] <= 10]
        top100 = df_res[df_res["posicao"] <= 100]

        ocorrencias_top10 = int(top10["eh_suspeito"].sum())
        ocorrencias_top100 = int(top100["eh_suspeito"].sum())
        consultas_com_susp_top10 = int(
            top10.loc[top10["eh_suspeito"], "query_id"].nunique()
        )
        consultas_com_susp_top100 = int(
            top100.loc[top100["eh_suspeito"], "query_id"].nunique()
        )
        itens_unicos_top10 = int(
            top10.loc[top10["eh_suspeito"], "parent_asin"].nunique()
        )
        itens_unicos_top100 = int(
            top100.loc[top100["eh_suspeito"], "parent_asin"].nunique()
        )

        por_metodo[metodo] = {
            "n_linhas_top10": len(top10),
            "ocorrencias_top10": ocorrencias_top10,
            "pct_posicoes_top10": (
                100.0 * ocorrencias_top10 / len(top10) if len(top10) else 0.0
            ),
            "consultas_com_suspeito_top10": consultas_com_susp_top10,
            "pct_consultas_top10": (
                100.0 * consultas_com_susp_top10 / n_consultas_val if n_consultas_val else 0.0
            ),
            "itens_unicos_top10": itens_unicos_top10,
            "n_linhas_top100": len(top100),
            "ocorrencias_top100": ocorrencias_top100,
            "pct_posicoes_top100": (
                100.0 * ocorrencias_top100 / len(top100) if len(top100) else 0.0
            ),
            "consultas_com_suspeito_top100": consultas_com_susp_top100,
            "pct_consultas_top100": (
                100.0 * consultas_com_susp_top100 / n_consultas_val if n_consultas_val else 0.0
            ),
            "itens_unicos_top100": itens_unicos_top100,
        }

    return {
        "n_suspeitos": len(suspeitos),
        "n_consultas_val": n_consultas_val,
        "consultas_gabarito_suspeito": n_gabarito_suspeito,
        "pct_gabarito_suspeito": (
            100.0 * n_gabarito_suspeito / n_consultas_val if n_consultas_val else 0.0
        ),
        "metodos": por_metodo,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera artefatos/itens_suspeitos.parquet sem alterar outros arquivos."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Diretório de dados brutos (padrão: config.RAW).",
    )
    parser.add_argument(
        "--artefatos",
        type=Path,
        default=None,
        help="Diretório de artefatos (padrão: config.ARTEFATOS).",
    )
    parser.add_argument(
        "--manuais",
        type=Path,
        default=None,
        help="CSV de itens suspeitos manuais (padrão: src/dados/suspeitos_manuais.csv).",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default=config.DUCKDB_MEMORY_LIMIT,
        help=f"Limite de memória do DuckDB (padrão: {config.DUCKDB_MEMORY_LIMIT}).",
    )
    parser.add_argument(
        "--relatorio-validacao",
        action="store_true",
        help="Também contabiliza suspeitos no top 10/100 e gabarito da validação.",
    )
    args = parser.parse_args(argv)

    caminho, _, resumo = gerar_itens_suspeitos(
        dir_raw=args.raw,
        dir_artefatos=args.artefatos,
        caminho_manuais=args.manuais,
        memory_limit=args.memory_limit,
    )
    pct = 100.0 * resumo.total_suspeitos / resumo.total_catalogo if resumo.total_catalogo else 0.0
    print(f"Arquivo gravado: {caminho}")
    print(
        f"Suspeitos: {resumo.total_suspeitos:,} / {resumo.total_catalogo:,} ({pct:.2f}%) "
        f"[regra={resumo.por_regra:,}, manual={resumo.por_manual:,}]"
    )
    if resumo.manuais_fora_catalogo:
        print(f"Aviso: {resumo.manuais_fora_catalogo} item(ns) manual(is) não encontrado(s) no catálogo.")

    if args.relatorio_validacao:
        rel = contar_suspeitos_validacao(args.artefatos)
        print("\n=== Validação (split val) ===")
        print(
            f"Consultas com gabarito suspeito: "
            f"{rel['consultas_gabarito_suspeito']:,} / {rel['n_consultas_val']:,} "
            f"({rel['pct_gabarito_suspeito']:.2f}%)"
        )
        for metodo, d in rel["metodos"].items():
            print(
                f"- {metodo}: "
                f"top10={d['ocorrencias_top10']:,}/{d['n_linhas_top10']:,} ({d['pct_posicoes_top10']:.2f}%, "
                f"{d['consultas_com_suspeito_top10']:,} consultas [{d['pct_consultas_top10']:.2f}%], "
                f"{d['itens_unicos_top10']:,} itens únicos) | "
                f"top100={d['ocorrencias_top100']:,}/{d['n_linhas_top100']:,} ({d['pct_posicoes_top100']:.2f}%, "
                f"{d['consultas_com_suspeito_top100']:,} consultas [{d['pct_consultas_top100']:.2f}%], "
                f"{d['itens_unicos_top100']:,} itens únicos)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
