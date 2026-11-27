"""Geração do catálogo aumentado com reviews do treino (T15).

Lê ``Video_Games.jsonl`` (somente leitura) em ``config.RAW`` e o catálogo base
em ``config.ARTEFATOS / catalogo.parquet``, aplicando as regras fixas da T15:

1. Mesma deduplicação da T01: uma review por ``(user_id, parent_asin, texto)``,
   mantendo o menor ``timestamp`` (desempate: menor ``nota``, depois ``asin``),
   antes de qualquer filtro temporal ou de tamanho.
2. Somente reviews de treino (``timestamp < config.TS_FIM_TREINO``) e de jogos
   presentes no catálogo.
3. Somente reviews com ``length(text) >= 100`` no texto original; todas as notas.
4. No máximo ``--max-reviews`` (padrão 10) por jogo, as mais recentes, com
   desempate determinístico (sem ordenar por ``helpful_vote``).
5. Limpa HTML (``src.dados.texto.limpar_html``) e anexa após o ``texto``
   original separado por espaço. Jogos sem review elegível ficam inalterados,
   e todas as demais colunas do catálogo permanecem idênticas.

Grava somente em ``<ARTEFATOS>/com_reviews/`` (``catalogo.parquet`` e
``geracao.json``).

Uso via CLI:
    python -m src.dados.gerar_com_reviews
    python -m src.dados.gerar_com_reviews --max-reviews 10 --json
"""

from __future__ import annotations

import argparse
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
from src.contratos import validar_dataframe, validar_parquet
from src.dados.texto import limpar_html

MAX_REVIEWS_PADRAO: int = 10


def _resolver_arquivo_bruto(dir_raw: Path, nome_base: str) -> Path:
    """Resolve ``<nome_base>.jsonl`` ou fallback ``<nome_base>.jsonl.gz``."""
    for sufixo in (".jsonl", ".jsonl.gz"):
        caminho = dir_raw / f"{nome_base}{sufixo}"
        if caminho.exists():
            return caminho
    raise FileNotFoundError(
        f"Arquivo bruto não encontrado em {dir_raw}: esperado {nome_base}.jsonl ou {nome_base}.jsonl.gz"
    )


def _resumo_numerico(valores: np.ndarray) -> dict[str, int | float]:
    """Calcula estatísticas descritivas básicas de um vetor numérico."""
    arr = np.asarray(valores, dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "min": 0,
            "p25": 0.0,
            "mediana": 0.0,
            "media": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "max": 0,
            "total": 0,
        }
    p25, p50, p75, p90, p99 = np.percentile(arr, [25, 50, 75, 90, 99])
    return {
        "n": int(arr.size),
        "min": int(arr.min()),
        "p25": round(float(p25), 2),
        "mediana": round(float(p50), 2),
        "media": round(float(arr.mean()), 2),
        "p75": round(float(p75), 2),
        "p90": round(float(p90), 2),
        "p99": round(float(p99), 2),
        "max": int(arr.max()),
        "total": int(arr.sum()),
    }


def gerar_catalogo_com_reviews(
    dir_raw: str | Path | None = None,
    dir_artefatos: str | Path | None = None,
    dir_saida: str | Path | None = None,
    *,
    max_reviews: int = MAX_REVIEWS_PADRAO,
    memory_limit: str = config.DUCKDB_MEMORY_LIMIT,
) -> tuple[Path, dict[str, Any]]:
    """Gera ``catalogo.parquet`` aumentado com reviews do treino em ``com_reviews/``."""
    if max_reviews < 0:
        raise ValueError(f"max_reviews deve ser >= 0, recebido {max_reviews}.")

    inicio = time.perf_counter()
    raiz_raw = Path(dir_raw).expanduser().resolve() if dir_raw is not None else config.RAW
    raiz_art = resolver_dir_artefatos(Path(dir_artefatos) if dir_artefatos is not None else None)
    raiz_saida = (
        Path(dir_saida).expanduser().resolve()
        if dir_saida is not None
        else (raiz_art / "com_reviews").resolve()
    )

    if raiz_saida in (raiz_art, (raiz_art / "resultados").resolve()):
        raise ValueError("A saída não pode sobrescrever artefatos/ nem artefatos/resultados/.")

    catalogo_orig = validar_parquet(raiz_art / "catalogo.parquet", "catalogo")
    arq_reviews = _resolver_arquivo_bruto(raiz_raw, "Video_Games")

    # Executa deduplicação e seleção via DuckDB respeitando o limite de memória.
    with tempfile.TemporaryDirectory(prefix="t15_duckdb_") as dir_temp:
        con = duckdb.connect()
        try:
            con.execute(f"SET memory_limit='{memory_limit}'")
            con.execute(f"SET temp_directory='{Path(dir_temp).as_posix()}'")

            df_asins = pd.DataFrame({"parent_asin": catalogo_orig["parent_asin"].astype(str)})
            con.register("catalogo_asins", df_asins)
            rev_sql = arq_reviews.as_posix().replace("'", "''")

            # 1. Lê apenas reviews de jogos do catálogo (parent_asin está na chave de dedup).
            con.execute(
                f"""
                CREATE TABLE reviews_jogos_brutas AS
                SELECT
                    r.user_id,
                    r.parent_asin,
                    coalesce(r.asin, '') AS asin,
                    CAST(round(r.rating) AS INTEGER) AS nota,
                    r.timestamp,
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
                        'text': 'VARCHAR'
                    }}
                ) AS r
                INNER JOIN catalogo_asins AS m
                    ON r.parent_asin = m.parent_asin
                """
            )
            reviews_jogos_antes_dedup = int(
                con.execute("SELECT count(*) FROM reviews_jogos_brutas").fetchone()[0]
            )

            # 2. Mesma deduplicação da T01 antes dos filtros de split e tamanho.
            con.execute(
                """
                CREATE TABLE reviews_jogos_dedup AS
                SELECT
                    user_id,
                    parent_asin,
                    asin,
                    nota,
                    timestamp,
                    texto
                FROM reviews_jogos_brutas
                QUALIFY row_number() OVER (
                    PARTITION BY user_id, parent_asin, texto
                    ORDER BY timestamp ASC, nota ASC, asin ASC
                ) = 1
                """
            )
            con.execute("DROP TABLE reviews_jogos_brutas")

            reviews_jogos_depois_dedup = int(
                con.execute("SELECT count(*) FROM reviews_jogos_dedup").fetchone()[0]
            )
            reviews_jogos_removidas_dedup = (
                reviews_jogos_antes_dedup - reviews_jogos_depois_dedup
            )

            # 3. Contagens de treino (pós-dedup) e elegíveis (length >= 100, todas as notas).
            reviews_treino_dedup, reviews_treino_elegiveis = [
                int(v)
                for v in con.execute(
                    """
                    SELECT
                        count(*) FILTER (WHERE timestamp < ?),
                        count(*) FILTER (
                            WHERE timestamp < ?
                              AND length(texto) >= ?
                        )
                    FROM reviews_jogos_dedup
                    """,
                    [
                        config.TS_FIM_TREINO,
                        config.TS_FIM_TREINO,
                        config.TAMANHO_MIN_CONSULTA,
                    ],
                ).fetchone()
            ]

            # 4. Seleciona até max_reviews mais recentes por jogo (desempate determinístico).
            if max_reviews > 0:
                df_sel = con.execute(
                    """
                    SELECT
                        parent_asin,
                        timestamp,
                        texto
                    FROM (
                        SELECT
                            parent_asin,
                            timestamp,
                            texto,
                            row_number() OVER (
                                PARTITION BY parent_asin
                                ORDER BY timestamp DESC, user_id ASC, nota ASC, asin ASC, texto ASC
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
                df_sel = pd.DataFrame(
                    {
                        "parent_asin": pd.Series(dtype="string"),
                        "timestamp": pd.Series(dtype="int64"),
                        "texto": pd.Series(dtype="string"),
                    }
                )
        finally:
            con.close()

    # 5. Limpa HTML das reviews selecionadas e agrupa por jogo (ordem: mais recente primeiro).
    reviews_por_jogo: dict[str, list[str]] = defaultdict(list)
    reviews_selecionadas = len(df_sel)
    reviews_vazias_pos_html = 0
    reviews_indexadas = 0
    menor_ts_indexado: int | None = None
    maior_ts_indexado: int | None = None

    for row in df_sel.itertuples(index=False):
        limpo = limpar_html(str(row.texto))
        if not limpo:
            reviews_vazias_pos_html += 1
            continue
        asin = str(row.parent_asin)
        ts = int(row.timestamp)
        reviews_por_jogo[asin].append(limpo)
        reviews_indexadas += 1
        if menor_ts_indexado is None or ts < menor_ts_indexado:
            menor_ts_indexado = ts
        if maior_ts_indexado is None or ts > maior_ts_indexado:
            maior_ts_indexado = ts

    # 6. Monta o catálogo aumentado mantendo todas as demais colunas inalteradas.
    asins = catalogo_orig["parent_asin"].astype(str).tolist()
    textos_orig = catalogo_orig["texto"].fillna("").astype(str).tolist()
    textos_novos: list[str] = []
    n_revs_por_jogo = np.zeros(len(asins), dtype=np.int64)

    for i, (asin, texto_orig) in enumerate(zip(asins, textos_orig, strict=True)):
        revs = reviews_por_jogo.get(asin)
        if revs:
            n_revs_por_jogo[i] = len(revs)
            bloco_reviews = " ".join(revs)
            texto_novo = f"{texto_orig} {bloco_reviews}" if texto_orig else bloco_reviews
        else:
            texto_novo = texto_orig
        textos_novos.append(texto_novo)

    df_aumentado = catalogo_orig.copy()
    df_aumentado["texto"] = pd.Series(textos_novos, dtype=catalogo_orig["texto"].dtype)
    validar_dataframe(df_aumentado, "catalogo")

    raiz_saida.mkdir(parents=True, exist_ok=True)
    caminho_catalogo = raiz_saida / "catalogo.parquet"
    df_aumentado.to_parquet(caminho_catalogo, index=False)
    validar_parquet(caminho_catalogo, "catalogo")

    # 7. Estatísticas obrigatórias para conferência e relatório.
    soma_n_reviews_catalogo = int(catalogo_orig["n_reviews_treino"].sum())
    mask_com_rev = n_revs_por_jogo > 0
    total_jogos = len(asins)
    jogos_com_reviews = int(mask_com_rev.sum())
    jogos_sem_reviews = total_jogos - jogos_com_reviews

    contagem_dist = Counter(int(x) for x in n_revs_por_jogo.tolist())
    distribuicao = {str(k): int(contagem_dist.get(k, 0)) for k in range(max_reviews + 1)}

    chars_antes = np.array([len(t) for t in textos_orig], dtype=np.int64)
    chars_depois = np.array([len(t) for t in textos_novos], dtype=np.int64)
    palavras_antes = np.array([len(t.split()) for t in textos_orig], dtype=np.int64)
    palavras_depois = np.array([len(t.split()) for t in textos_novos], dtype=np.int64)

    resumo: dict[str, Any] = {
        "parametros": {
            "max_reviews": max_reviews,
            "tamanho_min_review": config.TAMANHO_MIN_CONSULTA,
            "ts_fim_treino": config.TS_FIM_TREINO,
            "memory_limit": memory_limit,
            "ordem_reviews": "mais_recente_primeiro (timestamp DESC, user_id ASC, nota ASC, asin ASC, texto ASC)",
        },
        "caminho_catalogo": str(caminho_catalogo),
        "contagens": {
            "reviews_jogos_antes_dedup": reviews_jogos_antes_dedup,
            "reviews_jogos_depois_dedup": reviews_jogos_depois_dedup,
            "reviews_jogos_removidas_dedup": reviews_jogos_removidas_dedup,
            "reviews_treino_dedup": reviews_treino_dedup,
            "soma_n_reviews_treino_catalogo": soma_n_reviews_catalogo,
            "treino_bate_com_catalogo": reviews_treino_dedup == soma_n_reviews_catalogo,
            "reviews_treino_elegiveis": reviews_treino_elegiveis,
            "reviews_selecionadas": reviews_selecionadas,
            "reviews_vazias_pos_html": reviews_vazias_pos_html,
            "reviews_indexadas": reviews_indexadas,
        },
        "temporal": {
            "ts_fim_treino": config.TS_FIM_TREINO,
            "menor_timestamp_indexado": menor_ts_indexado,
            "maior_timestamp_indexado": maior_ts_indexado,
            "maior_ts_menor_que_ts_fim_treino": (
                maior_ts_indexado is None or maior_ts_indexado < config.TS_FIM_TREINO
            ),
        },
        "jogos": {
            "total_jogos": total_jogos,
            "jogos_com_reviews": jogos_com_reviews,
            "jogos_sem_reviews": jogos_sem_reviews,
            "pct_jogos_com_reviews": round(
                100.0 * jogos_com_reviews / total_jogos, 2
            )
            if total_jogos
            else 0.0,
            "distribuicao_reviews_por_jogo": distribuicao,
            "reviews_por_jogo_todos": _resumo_numerico(n_revs_por_jogo),
            "reviews_por_jogo_com_reviews": _resumo_numerico(n_revs_por_jogo[mask_com_rev]),
        },
        "tamanho_texto": {
            "todos_chars_antes": _resumo_numerico(chars_antes),
            "todos_chars_depois": _resumo_numerico(chars_depois),
            "todos_palavras_antes": _resumo_numerico(palavras_antes),
            "todos_palavras_depois": _resumo_numerico(palavras_depois),
            "com_reviews_chars_antes": _resumo_numerico(chars_antes[mask_com_rev]),
            "com_reviews_chars_depois": _resumo_numerico(chars_depois[mask_com_rev]),
            "com_reviews_palavras_antes": _resumo_numerico(palavras_antes[mask_com_rev]),
            "com_reviews_palavras_depois": _resumo_numerico(palavras_depois[mask_com_rev]),
        },
        "tempo_segundos": round(time.perf_counter() - inicio, 2),
    }

    (raiz_saida / "geracao.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return caminho_catalogo, resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera catálogo aumentado com reviews do treino (T15)."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Diretório com Video_Games.jsonl (padrão: config.RAW).",
    )
    parser.add_argument(
        "--artefatos",
        type=Path,
        default=None,
        help="Diretório de artefatos base (padrão: config.ARTEFATOS).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Diretório de saída (padrão: <ARTEFATOS>/com_reviews).",
    )
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=MAX_REVIEWS_PADRAO,
        help=f"Máximo de reviews do treino anexadas por jogo (padrão: {MAX_REVIEWS_PADRAO}).",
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

    caminho, resumo = gerar_catalogo_com_reviews(
        dir_raw=args.raw,
        dir_artefatos=args.artefatos,
        dir_saida=args.saida,
        max_reviews=args.max_reviews,
        memory_limit=args.memory_limit,
    )

    if args.saida_json:
        print(json.dumps(resumo, ensure_ascii=False, indent=2))
    else:
        c = resumo["contagens"]
        t = resumo["temporal"]
        j = resumo["jogos"]
        sz = resumo["tamanho_texto"]
        print(f"Catálogo aumentado gravado em: {caminho}")
        print(
            f"Reviews jogos: {c['reviews_jogos_antes_dedup']:,} -> {c['reviews_jogos_depois_dedup']:,} pós-dedup "
            f"(removidas={c['reviews_jogos_removidas_dedup']:,})"
        )
        print(
            f"Reviews treino pós-dedup: {c['reviews_treino_dedup']:,} | "
            f"soma n_reviews_treino catálogo: {c['soma_n_reviews_treino_catalogo']:,} | "
            f"bate={c['treino_bate_com_catalogo']}"
        )
        print(
            f"Elegíveis (len>=100): {c['reviews_treino_elegiveis']:,} | "
            f"selecionadas (cap {resumo['parametros']['max_reviews']}): {c['reviews_selecionadas']:,} | "
            f"indexadas: {c['reviews_indexadas']:,} (vazias pós-HTML: {c['reviews_vazias_pos_html']:,})"
        )
        print(
            f"Maior timestamp indexado: {t['maior_timestamp_indexado']} "
            f"(< TS_FIM_TREINO={t['ts_fim_treino']}: {t['maior_ts_menor_que_ts_fim_treino']})"
        )
        print(
            f"Jogos com reviews: {j['jogos_com_reviews']:,} / {j['total_jogos']:,} "
            f"({j['pct_jogos_com_reviews']:.2f}%)"
        )
        print(
            f"Texto (todos, chars): mediana {sz['todos_chars_antes']['mediana']} -> {sz['todos_chars_depois']['mediana']} | "
            f"média {sz['todos_chars_antes']['media']} -> {sz['todos_chars_depois']['media']}"
        )
        print(f"Tempo: {resumo['tempo_segundos']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
