"""Reconstrução das partes do texto por jogo para comparação na web (T16).

Gera ``<ARTEFATOS>/com_reviews_uteis/segmentos.parquet`` com cada trecho
indexado separado por origem (``titulo``, ``features``, ``descricao`` e
``review``), seguindo a mesma lógica de T01 (``_montar_texto_catalogo``) e
T15b (``gerar_com_reviews``).

Antes de gravar, confere 100% dos jogos contra ``catalogo.parquet`` (sem
reviews) e ``com_reviews_uteis/catalogo.parquet`` (com reviews). Se houver
qualquer divergência, falha e relata sem ajustar o texto.

Uso via CLI:
    python -m src.dados.segmentos
    python -m src.dados.segmentos --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src import config
from src.busca._comum import resolver_dir_artefatos
from src.contratos import validar_parquet
from src.dados.gerar import _montar_texto_catalogo, _resolver_arquivo_bruto
from src.dados.gerar_com_reviews import (
    MAX_CHARS_REVIEW_PADRAO,
    MAX_REVIEWS_PADRAO,
    ORDENACAO_PADRAO,
    ORDENACOES,
    SUBDIR_PADRAO,
    cortar_texto,
)
from src.dados.texto import limpar_html

PARTES_VALIDAS: tuple[str, ...] = ("titulo", "features", "descricao", "review")
COLUNAS_SEGMENTOS: tuple[str, ...] = (
    "parent_asin",
    "ordem",
    "parte",
    "texto",
    "nota",
    "helpful_vote",
    "timestamp",
    "cortada",
)
ROW_GROUP_SIZE: int = 16_384


def extrair_partes_catalogo(
    titulo: Any,
    features: Any,
    description: Any,
) -> list[tuple[str, str]]:
    """Separa título, features e descrição com a mesma lógica de ``_montar_texto_catalogo``.

    Blocos ausentes ou vazios após ``limpar_html`` não são emitidos.
    """
    partes: list[tuple[str, str]] = []

    # Reproduz exatamente gerar.py: limpar_html(row.title) antes de _montar_texto_catalogo
    titulo_passo1 = limpar_html(titulo) if isinstance(titulo, str) else ""
    titulo_limpo = limpar_html(titulo_passo1)
    if titulo_limpo:
        partes.append(("titulo", titulo_limpo))

    for nome, campo in (("features", features), ("descricao", description)):
        pedacos: list[str] = []
        if campo is None:
            continue
        if isinstance(campo, str):
            item = limpar_html(campo)
            if item:
                pedacos.append(item)
        elif isinstance(campo, (list, tuple, np.ndarray)):
            for elem in campo:
                if isinstance(elem, str):
                    item = limpar_html(elem)
                    if item:
                        pedacos.append(item)
        if pedacos:
            partes.append((nome, " ".join(pedacos)))

    return partes


def _validar_estrutura_segmentos(df_seg: pd.DataFrame) -> None:
    """Valida colunas, tipos lógicos e invariantes do DataFrame de segmentos."""
    faltando = [c for c in COLUNAS_SEGMENTOS if c not in df_seg.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes em segmentos: {faltando}")

    if df_seg.empty:
        return

    invalidas = set(df_seg["parte"].dropna().astype(str)) - set(PARTES_VALIDAS)
    if invalidas:
        raise ValueError(f"Valores inválidos na coluna 'parte': {sorted(invalidas)}")

    if df_seg["texto"].isna().any() or (df_seg["texto"].astype(str) == "").any():
        raise ValueError("Segmentos não podem conter texto nulo ou vazio.")

    eh_review = df_seg["parte"] == "review"
    for col in ("nota", "helpful_vote", "timestamp", "cortada"):
        if df_seg.loc[eh_review, col].isna().any():
            raise ValueError(f"Coluna '{col}' contém valor nulo em linha de review.")
        if df_seg.loc[~eh_review, col].notna().any():
            raise ValueError(f"Coluna '{col}' deve ser nula fora de reviews.")


def conferir_segmentos(
    df_seg: pd.DataFrame,
    df_catalogo_sem: pd.DataFrame,
    df_catalogo_com: pd.DataFrame,
) -> dict[str, Any]:
    """Confere 100% dos jogos contra os dois catálogos (sem e com reviews).

    Juntar as partes com espaço deve reproduzir exatamente ``texto`` em ambos.
    Se qualquer jogo divergir, levanta ``ValueError`` detalhando a amostra.
    """
    _validar_estrutura_segmentos(df_seg)

    sem_por_asin = dict(
        zip(
            df_catalogo_sem["parent_asin"].astype(str),
            df_catalogo_sem["texto"].fillna("").astype(str),
            strict=True,
        )
    )
    com_por_asin = dict(
        zip(
            df_catalogo_com["parent_asin"].astype(str),
            df_catalogo_com["texto"].fillna("").astype(str),
            strict=True,
        )
    )

    if set(sem_por_asin) != set(com_por_asin):
        so_sem = len(set(sem_por_asin) - set(com_por_asin))
        so_com = len(set(com_por_asin) - set(sem_por_asin))
        raise ValueError(
            f"Conjunto de parent_asin difere entre os catálogos (só sem={so_sem}, só com={so_com})."
        )

    asins_seg = set(df_seg["parent_asin"].astype(str)) if not df_seg.empty else set()
    extras = asins_seg - set(sem_por_asin)
    if extras:
        raise ValueError(
            f"Segmentos contém {len(extras)} parent_asin fora do catálogo (ex.: {sorted(extras)[:5]})."
        )

    partes_sem_por_asin: dict[str, list[str]] = defaultdict(list)
    partes_com_por_asin: dict[str, list[str]] = defaultdict(list)

    if not df_seg.empty:
        ordenado = df_seg.sort_values(["parent_asin", "ordem"], kind="mergesort")
        for asin, parte, texto in zip(
            ordenado["parent_asin"].astype(str),
            ordenado["parte"].astype(str),
            ordenado["texto"].astype(str),
            strict=True,
        ):
            if parte != "review":
                partes_sem_por_asin[asin].append(texto)
            partes_com_por_asin[asin].append(texto)

    divergencias_sem: list[dict[str, Any]] = []
    divergencias_com: list[dict[str, Any]] = []
    total_jogos = len(sem_por_asin)

    for asin in sorted(sem_por_asin):
        esperado_sem = sem_por_asin[asin]
        reconstruido_sem = " ".join(partes_sem_por_asin.get(asin, ()))
        if reconstruido_sem != esperado_sem:
            divergencias_sem.append(
                {
                    "parent_asin": asin,
                    "len_esperado": len(esperado_sem),
                    "len_reconstruido": len(reconstruido_sem),
                }
            )

        esperado_com = com_por_asin[asin]
        reconstruido_com = " ".join(partes_com_por_asin.get(asin, ()))
        if reconstruido_com != esperado_com:
            divergencias_com.append(
                {
                    "parent_asin": asin,
                    "len_esperado": len(esperado_com),
                    "len_reconstruido": len(reconstruido_com),
                }
            )

    if divergencias_sem or divergencias_com:
        amostra_sem = divergencias_sem[:5]
        amostra_com = divergencias_com[:5]
        raise ValueError(
            "Divergência na conferência de reconstrução dos textos: "
            f"sem_reviews={len(divergencias_sem)}/{total_jogos} (amostra={amostra_sem}), "
            f"com_reviews={len(divergencias_com)}/{total_jogos} (amostra={amostra_com})."
        )

    return {
        "total_jogos": total_jogos,
        "conferidos_sem_reviews": total_jogos,
        "conferidos_com_reviews": total_jogos,
        "divergencias_sem_reviews": 0,
        "divergencias_com_reviews": 0,
        "todos_identicos": True,
    }


def gerar_segmentos(
    dir_raw: str | Path | None = None,
    dir_artefatos: str | Path | None = None,
    dir_com_reviews: str | Path | None = None,
    caminho_saida: str | Path | None = None,
    *,
    ordenacao: str = ORDENACAO_PADRAO,
    max_reviews: int = MAX_REVIEWS_PADRAO,
    max_chars: int | None = MAX_CHARS_REVIEW_PADRAO,
    memory_limit: str = config.DUCKDB_MEMORY_LIMIT,
) -> tuple[Path, dict[str, Any]]:
    """Reconstrói e grava ``segmentos.parquet`` após conferir 100% dos jogos."""
    if ordenacao not in ORDENACOES:
        raise ValueError(f"Ordenação inválida: {ordenacao!r}. Use uma de {ORDENACOES}.")
    if max_reviews < 0:
        raise ValueError(f"max_reviews deve ser >= 0, recebido {max_reviews}.")
    if max_chars is not None and max_chars < 0:
        raise ValueError(f"max_chars deve ser >= 0 ou None, recebido {max_chars}.")

    teto_chars = max_chars if (max_chars is not None and max_chars > 0) else None
    inicio = time.perf_counter()

    raiz_raw = Path(dir_raw).expanduser().resolve() if dir_raw is not None else config.RAW
    raiz_art = resolver_dir_artefatos(Path(dir_artefatos) if dir_artefatos is not None else None)
    raiz_com = (
        Path(dir_com_reviews).expanduser().resolve()
        if dir_com_reviews is not None
        else (raiz_art / SUBDIR_PADRAO).resolve()
    )
    destino = (
        Path(caminho_saida).expanduser().resolve()
        if caminho_saida is not None
        else (raiz_com / "segmentos.parquet").resolve()
    )

    if destino.name == "catalogo.parquet":
        raise ValueError("A saída de segmentos não pode sobrescrever catalogo.parquet.")

    cat_sem = validar_parquet(raiz_art / "catalogo.parquet", "catalogo")
    cat_com = validar_parquet(raiz_com / "catalogo.parquet", "catalogo")
    arq_meta = _resolver_arquivo_bruto(raiz_raw, "meta_Video_Games")
    arq_reviews = _resolver_arquivo_bruto(raiz_raw, "Video_Games")

    if ordenacao == "uteis":
        clausula_ordem = "helpful_vote DESC, timestamp DESC, user_id ASC, nota ASC, asin ASC, texto ASC"
    else:
        clausula_ordem = "timestamp DESC, user_id ASC, nota ASC, asin ASC, texto ASC"

    with tempfile.TemporaryDirectory(prefix="t16_duckdb_") as dir_temp:
        con = duckdb.connect()
        try:
            con.execute(f"SET memory_limit='{memory_limit}'")
            con.execute(f"SET temp_directory='{Path(dir_temp).as_posix()}'")

            df_asins = pd.DataFrame({"parent_asin": cat_sem["parent_asin"].astype(str)})
            con.register("catalogo_asins", df_asins)
            meta_sql = arq_meta.as_posix().replace("'", "''")
            rev_sql = arq_reviews.as_posix().replace("'", "''")

            # 1. Metadados dos jogos com a mesma consulta e filtro da T01
            df_meta = con.execute(
                f"""
                SELECT
                    m.parent_asin,
                    coalesce(m.title, '') AS title,
                    m.features,
                    m.description
                FROM (
                    SELECT
                        parent_asin,
                        title,
                        features,
                        description
                    FROM read_json(
                        '{meta_sql}',
                        format='newline_delimited',
                        maximum_object_size=50000000,
                        columns={{
                            'parent_asin': 'VARCHAR',
                            'title': 'VARCHAR',
                            'features': 'VARCHAR[]',
                            'description': 'VARCHAR[]',
                            'categories': 'VARCHAR[]'
                        }}
                    )
                    WHERE categories IS NOT NULL
                      AND len(categories) > 0
                      AND categories[-1] = ?
                    QUALIFY row_number() OVER (PARTITION BY parent_asin ORDER BY parent_asin) = 1
                ) AS m
                INNER JOIN catalogo_asins AS c
                    ON m.parent_asin = c.parent_asin
                ORDER BY m.parent_asin ASC
                """,
                [config.CATEGORIA_JOGOS],
            ).df()

            # 2. Reviews selecionadas com a mesma deduplicação e ordenação da T15b
            con.execute(
                f"""
                CREATE TABLE reviews_jogos_brutas AS
                SELECT
                    r.user_id,
                    r.parent_asin,
                    coalesce(r.asin, '') AS asin,
                    CAST(round(r.rating) AS INTEGER) AS nota,
                    r.timestamp,
                    coalesce(r.helpful_vote, 0) AS helpful_vote,
                    coalesce(r.text, '') AS texto
                FROM read_json(
                    '{rev_sql}',
                    format='newline_delimited',
                    columns={{
                        'user_id': 'VARCHAR',
                        'parent_asin': 'VARCHAR',
                        'asin': 'VARCHAR',
                        'rating': 'DOUBLE',
                        'timestamp': 'BIGINT',
                        'helpful_vote': 'BIGINT',
                        'text': 'VARCHAR'
                    }}
                ) AS r
                INNER JOIN catalogo_asins AS c
                    ON r.parent_asin = c.parent_asin
                """
            )

            con.execute(
                """
                CREATE TABLE reviews_jogos_dedup AS
                SELECT
                    user_id,
                    parent_asin,
                    asin,
                    nota,
                    timestamp,
                    helpful_vote,
                    texto
                FROM reviews_jogos_brutas
                QUALIFY row_number() OVER (
                    PARTITION BY user_id, parent_asin, texto
                    ORDER BY timestamp ASC, nota ASC, asin ASC
                ) = 1
                """
            )
            con.execute("DROP TABLE reviews_jogos_brutas")

            if max_reviews > 0:
                df_revs = con.execute(
                    f"""
                    SELECT
                        parent_asin,
                        nota,
                        helpful_vote,
                        timestamp,
                        texto
                    FROM (
                        SELECT
                            parent_asin,
                            nota,
                            helpful_vote,
                            timestamp,
                            texto,
                            row_number() OVER (
                                PARTITION BY parent_asin
                                ORDER BY {clausula_ordem}
                            ) AS ordem
                        FROM reviews_jogos_dedup
                        WHERE timestamp < ?
                          AND length(texto) >= ?
                    )
                    WHERE ordem <= ?
                    ORDER BY parent_asin ASC, ordem ASC
                    """,
                    [
                        config.TS_FIM_TREINO,
                        config.TAMANHO_MIN_CONSULTA,
                        max_reviews,
                    ],
                ).df()
            else:
                df_revs = pd.DataFrame(
                    columns=["parent_asin", "nota", "helpful_vote", "timestamp", "texto"]
                )
        finally:
            con.close()

    # Agrupa reviews limpas e cortadas por parent_asin na ordem exata da seleção
    reviews_por_asin: dict[str, list[tuple[str, int, int, int, bool]]] = defaultdict(list)
    reviews_cortadas = 0
    for row in df_revs.itertuples(index=False):
        limpo = limpar_html(str(row.texto))
        if not limpo:
            continue
        limpo, cortada = cortar_texto(limpo, teto_chars)
        if cortada:
            reviews_cortadas += 1
        reviews_por_asin[str(row.parent_asin)].append(
            (limpo, int(row.nota), int(row.helpful_vote), int(row.timestamp), bool(cortada))
        )

    # Monta linhas ordenadas por parent_asin e ordem sequencial (1-based)
    col_asin: list[str] = []
    col_ordem: list[int] = []
    col_parte: list[str] = []
    col_texto: list[str] = []
    col_nota: list[int | None] = []
    col_votos: list[int | None] = []
    col_ts: list[int | None] = []
    col_cortada: list[bool | None] = []

    contagem_partes: Counter[str] = Counter()
    jogos_sem_features = 0
    jogos_sem_descricao = 0
    jogos_com_reviews = 0
    jogos_sem_texto_catalogo = 0

    for row in df_meta.itertuples(index=False):
        asin = str(row.parent_asin)
        partes_cat = extrair_partes_catalogo(row.title, row.features, row.description)
        nomes_cat = {nome for nome, _ in partes_cat}

        # Conferência local com _montar_texto_catalogo da T01
        titulo_t01 = limpar_html(row.title) if isinstance(row.title, str) else ""
        esperado_t01 = _montar_texto_catalogo(titulo_t01, row.features, row.description)
        reconstruido_cat = " ".join(texto for _, texto in partes_cat)
        if reconstruido_cat != esperado_t01:
            raise ValueError(
                f"Reconstrução local divergiu de _montar_texto_catalogo em {asin}."
            )

        if not partes_cat:
            jogos_sem_texto_catalogo += 1
        if "features" not in nomes_cat:
            jogos_sem_features += 1
        if "descricao" not in nomes_cat:
            jogos_sem_descricao += 1

        ordem = 1
        for nome, texto in partes_cat:
            col_asin.append(asin)
            col_ordem.append(ordem)
            col_parte.append(nome)
            col_texto.append(texto)
            col_nota.append(None)
            col_votos.append(None)
            col_ts.append(None)
            col_cortada.append(None)
            contagem_partes[nome] += 1
            ordem += 1

        revs = reviews_por_asin.get(asin, ())
        if revs:
            jogos_com_reviews += 1
        for texto_rev, nota, votos, ts, cortada in revs:
            col_asin.append(asin)
            col_ordem.append(ordem)
            col_parte.append("review")
            col_texto.append(texto_rev)
            col_nota.append(nota)
            col_votos.append(votos)
            col_ts.append(ts)
            col_cortada.append(cortada)
            contagem_partes["review"] += 1
            ordem += 1

    df_seg = pd.DataFrame(
        {
            "parent_asin": pd.Series(col_asin, dtype="string"),
            "ordem": pd.Series(col_ordem, dtype="int64"),
            "parte": pd.Series(col_parte, dtype="string"),
            "texto": pd.Series(col_texto, dtype="string"),
            "nota": pd.Series(col_nota, dtype="Int64"),
            "helpful_vote": pd.Series(col_votos, dtype="Int64"),
            "timestamp": pd.Series(col_ts, dtype="Int64"),
            "cortada": pd.Series(col_cortada, dtype="boolean"),
        }
    )

    # Conferência obrigatória contra 100% dos jogos dos dois catálogos antes de gravar
    conferencia = conferir_segmentos(df_seg, cat_sem, cat_com)

    destino.parent.mkdir(parents=True, exist_ok=True)
    df_seg.to_parquet(
        destino,
        index=False,
        engine="pyarrow",
        row_group_size=ROW_GROUP_SIZE,
    )
    sha256_seg = hashlib.sha256(destino.read_bytes()).hexdigest()

    total_jogos = len(cat_sem)
    resumo: dict[str, Any] = {
        "caminho_saida": str(destino),
        "sha256": sha256_seg,
        "tamanho_bytes": destino.stat().st_size,
        "parametros": {
            "ordenacao": ordenacao,
            "max_reviews": max_reviews,
            "max_chars": teto_chars,
            "memory_limit": memory_limit,
            "row_group_size": ROW_GROUP_SIZE,
        },
        "conferencia": conferencia,
        "contagens": {
            "total_linhas": len(df_seg),
            "por_parte": {p: int(contagem_partes.get(p, 0)) for p in PARTES_VALIDAS},
            "reviews_cortadas": reviews_cortadas,
            "jogos_com_reviews": jogos_com_reviews,
            "jogos_sem_reviews": total_jogos - jogos_com_reviews,
            "jogos_sem_features": jogos_sem_features,
            "jogos_sem_descricao": jogos_sem_descricao,
            "jogos_sem_texto_catalogo": jogos_sem_texto_catalogo,
        },
        "tempo_segundos": round(time.perf_counter() - inicio, 2),
    }
    return destino, resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera segmentos.parquet com as partes do texto por jogo e confere 100% dos catálogos."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Diretório com meta_Video_Games.jsonl e Video_Games.jsonl (padrão: config.RAW).",
    )
    parser.add_argument(
        "--artefatos",
        type=Path,
        default=None,
        help="Diretório de artefatos base (padrão: config.ARTEFATOS).",
    )
    parser.add_argument(
        "--com-reviews",
        type=Path,
        default=None,
        help=f"Diretório do catálogo aumentado (padrão: <ARTEFATOS>/{SUBDIR_PADRAO}).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help=f"Arquivo Parquet de saída (padrão: <ARTEFATOS>/{SUBDIR_PADRAO}/segmentos.parquet).",
    )
    parser.add_argument(
        "--ordenacao",
        choices=list(ORDENACOES),
        default=ORDENACAO_PADRAO,
        help=f"Critério de seleção das reviews (padrão: {ORDENACAO_PADRAO}).",
    )
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=MAX_REVIEWS_PADRAO,
        help=f"Máximo de reviews por jogo (padrão: {MAX_REVIEWS_PADRAO}).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=MAX_CHARS_REVIEW_PADRAO,
        help=f"Teto de caracteres por review pós-HTML; 0 desativa (padrão: {MAX_CHARS_REVIEW_PADRAO}).",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default=config.DUCKDB_MEMORY_LIMIT,
        help=f"Limite de memória do DuckDB (padrão: {config.DUCKDB_MEMORY_LIMIT}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="saida_json",
        help="Imprime o resumo completo em JSON.",
    )
    args = parser.parse_args(argv)

    destino, resumo = gerar_segmentos(
        dir_raw=args.raw,
        dir_artefatos=args.artefatos,
        dir_com_reviews=args.com_reviews,
        caminho_saida=args.saida,
        ordenacao=args.ordenacao,
        max_reviews=args.max_reviews,
        max_chars=args.max_chars,
        memory_limit=args.memory_limit,
    )

    if args.saida_json:
        print(json.dumps(resumo, ensure_ascii=False, indent=2))
    else:
        conf = resumo["conferencia"]
        cont = resumo["contagens"]
        partes = cont["por_parte"]
        print(f"Segmentos gravados em: {destino}")
        print(f"SHA-256: {resumo['sha256']}")
        print(
            f"Conferência: {conf['conferidos_sem_reviews']:,}/{conf['total_jogos']:,} sem reviews "
            f"e {conf['conferidos_com_reviews']:,}/{conf['total_jogos']:,} com reviews "
            f"(divergências: {conf['divergencias_sem_reviews']} / {conf['divergencias_com_reviews']})"
        )
        print(
            f"Linhas: {cont['total_linhas']:,} "
            f"(titulo={partes['titulo']:,}, features={partes['features']:,}, "
            f"descricao={partes['descricao']:,}, review={partes['review']:,})"
        )
        print(
            f"Reviews cortadas: {cont['reviews_cortadas']:,} | "
            f"jogos com reviews: {cont['jogos_com_reviews']:,} | "
            f"sem reviews: {cont['jogos_sem_reviews']:,}"
        )
        print(f"Tempo: {resumo['tempo_segundos']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
