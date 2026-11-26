"""Geração dos arquivos base do experimento (T01).

Lê os arquivos brutos em ``config.RAW`` (somente leitura) e grava em
``config.ARTEFATOS``:
- ``catalogo.parquet``
- ``popularidade.parquet``
- ``consultas_val.parquet``
- ``consultas_test.parquet``

Uso via CLI:
    python -m src.dados.gerar
    python -m src.dados.gerar --raw /caminho/raw --saida /caminho/saida
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src import config
from src.contratos import validar_parquet
from src.dados.texto import (
    consulta_cita_titulo,
    limpar_html,
    limpar_titulo,
    normalizar_texto,
)


@dataclass(frozen=True)
class RelatorioGeracao:
    """Contagens por etapa da geração dos arquivos base."""

    itens_meta_total: int
    itens_catalogo_jogos: int
    jogos_sem_titulo: int
    jogos_sem_texto: int
    jogos_com_imagem: int
    jogos_com_preco: int
    jogos_preco_nao_numerico: int
    reviews_brutas_total: int
    reviews_jogos_antes_dedup: int
    reviews_jogos_depois_dedup: int
    reviews_jogos_removidas_dedup: int
    reviews_jogos_treino: int
    reviews_jogos_val: int
    reviews_jogos_test_completo: int
    reviews_jogos_test_ate_corte: int
    reviews_jogos_descartadas_pos_corte: int
    consultas_val: int
    consultas_val_item_novo: int
    consultas_val_cita_titulo: int
    consultas_val_menor_100_pos_html: int
    consultas_test_antes_dedup_ate_corte: int
    consultas_test_completo_depois_dedup: int
    consultas_test: int
    consultas_test_item_novo: int
    consultas_test_cita_titulo: int
    consultas_test_menor_100_pos_html: int
    reviews_test_completo_cita_titulo: int
    pct_reviews_test_completo_cita_titulo: float
    jogos_popularidade: int
    duplicatas_chave_apos_dedup: int
    tempo_segundos: float

    def resumo_texto(self) -> str:
        """Formata um resumo legível das contagens por etapa."""
        pct_val_novo = (
            100.0 * self.consultas_val_item_novo / self.consultas_val
            if self.consultas_val
            else 0.0
        )
        pct_val_tit = (
            100.0 * self.consultas_val_cita_titulo / self.consultas_val
            if self.consultas_val
            else 0.0
        )
        pct_test_novo = (
            100.0 * self.consultas_test_item_novo / self.consultas_test
            if self.consultas_test
            else 0.0
        )
        pct_test_tit = (
            100.0 * self.consultas_test_cita_titulo / self.consultas_test
            if self.consultas_test
            else 0.0
        )
        linhas = [
            "=== Relatório de geração dos arquivos base (T01) ===",
            f"Metadados (total):                        {self.itens_meta_total:,}",
            f"Catálogo (jogos, categories[-1]='Games'): {self.itens_catalogo_jogos:,}",
            f"  - sem título:                           {self.jogos_sem_titulo:,}",
            f"  - sem texto (título+features+desc):     {self.jogos_sem_texto:,}",
            f"  - com imagem:                           {self.jogos_com_imagem:,}",
            f"  - com preço numérico:                   {self.jogos_com_preco:,}",
            f"  - preço não numérico (virou nulo):      {self.jogos_preco_nao_numerico:,}",
            f"Reviews brutas (todas as categorias):     {self.reviews_brutas_total:,}",
            f"Reviews de jogos (antes da dedup):        {self.reviews_jogos_antes_dedup:,}",
            f"Reviews de jogos (depois da dedup):       {self.reviews_jogos_depois_dedup:,}",
            f"  - removidas por texto repetido:         {self.reviews_jogos_removidas_dedup:,}",
            f"  - duplicatas restantes em (u,p,text):   {self.duplicatas_chave_apos_dedup:,}",
            f"Splits de reviews de jogos (pós-dedup):",
            f"  - treino (< TS_FIM_TREINO):             {self.reviews_jogos_treino:,}",
            f"  - validação:                            {self.reviews_jogos_val:,}",
            f"  - teste completo (>= TS_FIM_VAL):       {self.reviews_jogos_test_completo:,}",
            f"  - teste até mar/2023 (< TS_FIM_TESTE):  {self.reviews_jogos_test_ate_corte:,}",
            f"  - descartadas pós-corte (>= abr/2023):  {self.reviews_jogos_descartadas_pos_corte:,}",
            f"Popularidade (n_treino > 0):              {self.jogos_popularidade:,}",
            f"Consultas validação:                      {self.consultas_val:,}",
            f"  - item_novo:                            {self.consultas_val_item_novo:,} ({pct_val_novo:.2f}%)",
            f"  - cita_titulo:                          {self.consultas_val_cita_titulo:,} ({pct_val_tit:.2f}%)",
            f"  - < 100 chars após limpar HTML:         {self.consultas_val_menor_100_pos_html:,}",
            f"Consultas teste (antes dedup, até corte): {self.consultas_test_antes_dedup_ate_corte:,}",
            f"Consultas teste (pós-dedup, completo):    {self.consultas_test_completo_depois_dedup:,}",
            f"Consultas teste (pós-dedup, até corte):   {self.consultas_test:,}",
            f"  - item_novo:                            {self.consultas_test_item_novo:,} ({pct_test_novo:.2f}%)",
            f"  - cita_titulo:                          {self.consultas_test_cita_titulo:,} ({pct_test_tit:.2f}%)",
            f"  - < 100 chars após limpar HTML:         {self.consultas_test_menor_100_pos_html:,}",
            (
                "Reviews de teste completo que citam título: "
                f"{self.reviews_test_completo_cita_titulo:,} / {self.reviews_jogos_test_completo:,} "
                f"({self.pct_reviews_test_completo_cita_titulo:.2f}%)"
            ),
            f"Tempo total:                              {self.tempo_segundos:.1f}s",
        ]
        return "\n".join(linhas)


def _resolver_arquivo_bruto(dir_raw: Path, nome_base: str) -> Path:
    """Resolve ``<nome_base>.jsonl`` ou fallback ``<nome_base>.jsonl.gz``."""
    jsonl = dir_raw / f"{nome_base}.jsonl"
    if jsonl.exists():
        return jsonl
    gz = dir_raw / f"{nome_base}.jsonl.gz"
    if gz.exists():
        return gz
    raise FileNotFoundError(
        f"Arquivo bruto não encontrado em {dir_raw}: esperado {nome_base}.jsonl ou {nome_base}.jsonl.gz"
    )


def _extrair_imagem(images_raw: Any) -> str | None:
    """Escolhe a melhor URL de imagem de um item (prioriza variante MAIN e campo large)."""
    if images_raw is None:
        return None
    if isinstance(images_raw, str):
        try:
            images = json.loads(images_raw)
        except json.JSONDecodeError:
            return None
    else:
        images = images_raw

    if not isinstance(images, list) or not images:
        return None

    # Prioriza a imagem marcada como MAIN; se não houver, usa a primeira da lista.
    candidatos = [im for im in images if isinstance(im, dict) and im.get("variant") == "MAIN"]
    if not candidatos:
        candidatos = [im for im in images if isinstance(im, dict)]

    for item in candidatos:
        for campo in ("large", "hi_res", "thumb"):
            url = item.get(campo)
            if isinstance(url, str) and url.strip():
                return url.strip()

    # Fallback final caso o item MAIN não tivesse URL mas outra variante tenha.
    for item in images:
        if not isinstance(item, dict):
            continue
        for campo in ("large", "hi_res", "thumb"):
            url = item.get(campo)
            if isinstance(url, str) and url.strip():
                return url.strip()
    return None


def _converter_preco(valor: Any) -> tuple[float | None, bool]:
    """Converte ``price`` para float não negativo.

    Retorna ``(preco, era_nao_numerico)``. Valores nulos ou vazios retornam
    ``(None, False)``; strings não numéricas (ex.: ``"—"``, ``"from 29.99"``)
    retornam ``(None, True)``.
    """
    if valor is None or valor is pd.NA:
        return None, False
    if isinstance(valor, bool):
        return None, True
    if isinstance(valor, (int, float, np.number)):
        fval = float(valor)
        if math.isnan(fval):
            return None, False
        if math.isfinite(fval) and fval >= 0.0:
            return fval, False
        return None, True

    texto = str(valor).strip()
    if not texto or texto.lower() in {"nan", "none", "<na>"}:
        return None, False
    try:
        fval = float(texto)
    except ValueError:
        return None, True
    if math.isfinite(fval) and fval >= 0.0:
        return fval, False
    return None, True


def _montar_texto_catalogo(titulo: str, features: Any, description: Any) -> str:
    """Concatena título, features e descrição (já limpos de HTML), nessa ordem.

    Quando features e descrição estão ausentes/vazios, devolve apenas o título.
    """
    partes: list[str] = []
    titulo_limpo = limpar_html(titulo)
    if titulo_limpo:
        partes.append(titulo_limpo)

    for lista in (features, description):
        if lista is None:
            continue
        if isinstance(lista, str):
            item = limpar_html(lista)
            if item:
                partes.append(item)
            continue
        if isinstance(lista, (list, tuple, np.ndarray)):
            for elem in lista:
                if isinstance(elem, str):
                    item = limpar_html(elem)
                    if item:
                        partes.append(item)

    return " ".join(partes)


def _marcar_cita_titulo(
    df: pd.DataFrame,
    titulos_limpos: dict[str, str],
) -> pd.Series:
    """Calcula a coluna booleana ``cita_titulo`` usando mapa de títulos já limpos."""
    if df.empty:
        return pd.Series([], dtype="bool")

    resultado: list[bool] = []
    for asin, texto in zip(df["parent_asin"].tolist(), df["texto"].tolist()):
        t_limpo = titulos_limpos.get(asin, "")
        if not t_limpo:
            resultado.append(False)
            continue
        txt_limpo = normalizar_texto(texto)
        resultado.append(bool(txt_limpo) and (f" {t_limpo} " in f" {txt_limpo} "))
    return pd.Series(resultado, dtype="bool")


def _construir_consultas_split(
    df_bruto: pd.DataFrame,
    split: str,
    titulos_limpos: dict[str, str],
) -> pd.DataFrame:
    """Formata o DataFrame de consultas de um split (``val`` ou ``test``).

    A limpeza de HTML é aplicada aqui, DEPOIS da deduplicação, do filtro de
    100 caracteres e da ordenação determinística (que usam o texto original),
    preservando ``query_id`` e ordem das consultas. ``cita_titulo`` é calculado
    sobre o texto já limpo.
    """
    n = len(df_bruto)
    largura = max(5, len(str(max(n - 1, 0))))
    query_ids = [f"{split}_{i:0{largura}d}" for i in range(n)]
    textos_limpos = [limpar_html(t) for t in df_bruto["texto"].tolist()]

    df_out = pd.DataFrame(
        {
            "query_id": pd.Series(query_ids, dtype="string"),
            "texto": pd.Series(textos_limpos, dtype="string"),
            "parent_asin": df_bruto["parent_asin"].astype("string"),
            "nota": df_bruto["nota"].astype("int64"),
            "timestamp": df_bruto["timestamp"].astype("int64"),
            "item_novo": df_bruto["item_novo"].astype("bool"),
        }
    )
    df_out["cita_titulo"] = _marcar_cita_titulo(df_out, titulos_limpos).astype("bool")
    return df_out


def gerar_arquivos_base(
    dir_raw: str | Path | None = None,
    dir_saida: str | Path | None = None,
    *,
    memory_limit: str = config.DUCKDB_MEMORY_LIMIT,
) -> tuple[dict[str, Path], RelatorioGeracao]:
    """Gera e valida catálogo, popularidade e consultas (val/test).

    Lê os arquivos em ``dir_raw`` (padrão ``config.RAW``) sem modificá-los,
    grava os Parquets em ``dir_saida`` (padrão ``config.ARTEFATOS``) e valida
    todos os arquivos com ``src.contratos.validar_parquet``.
    """
    inicio = time.perf_counter()

    raiz_raw = Path(dir_raw) if dir_raw is not None else config.RAW
    raiz_saida = Path(dir_saida) if dir_saida is not None else config.ARTEFATOS
    raiz_saida.mkdir(parents=True, exist_ok=True)

    arq_meta = _resolver_arquivo_bruto(raiz_raw, "meta_Video_Games")
    arq_reviews = _resolver_arquivo_bruto(raiz_raw, "Video_Games")

    # Usa diretório temporário próprio para o spill do DuckDB e remove ao fim.
    with tempfile.TemporaryDirectory(prefix="t01_duckdb_") as dir_temp:
        con = duckdb.connect()
        try:
            con.execute(f"SET memory_limit='{memory_limit}'")
            con.execute(f"SET temp_directory='{Path(dir_temp).as_posix()}'")

            meta_sql = arq_meta.as_posix().replace("'", "''")
            rev_sql = arq_reviews.as_posix().replace("'", "''")

            # 1. Metadados: total geral e filtro somente jogos (categories[-1] = 'Games')
            itens_meta_total = int(
                con.execute(
                    f"""
                    SELECT count(*)
                    FROM read_json(
                        '{meta_sql}',
                        format='newline_delimited',
                        maximum_object_size=50000000,
                        columns={{'parent_asin': 'VARCHAR'}}
                    )
                    """
                ).fetchone()[0]
            )

            con.execute(
                f"""
                CREATE TABLE meta_jogos AS
                SELECT
                    parent_asin,
                    coalesce(title, '') AS title,
                    features,
                    description,
                    price,
                    images
                FROM read_json(
                    '{meta_sql}',
                    format='newline_delimited',
                    maximum_object_size=50000000,
                    columns={{
                        'parent_asin': 'VARCHAR',
                        'title': 'VARCHAR',
                        'features': 'VARCHAR[]',
                        'description': 'VARCHAR[]',
                        'price': 'VARCHAR',
                        'images': 'JSON',
                        'categories': 'VARCHAR[]'
                    }}
                )
                WHERE categories IS NOT NULL
                  AND len(categories) > 0
                  AND categories[-1] = ?
                QUALIFY row_number() OVER (PARTITION BY parent_asin ORDER BY parent_asin) = 1
                """,
                [config.CATEGORIA_JOGOS],
            )

            itens_catalogo_jogos = int(
                con.execute("SELECT count(*) FROM meta_jogos").fetchone()[0]
            )

            # 2. Reviews: contagem bruta global e seleção das reviews de jogos.
            # Como parent_asin faz parte da chave de deduplicação (user_id, parent_asin, text),
            # filtrar para jogos antes ou depois da deduplicação produz o mesmo conjunto
            # exato de reviews de jogos, economizando memória e disco temporário.
            reviews_brutas_total = int(
                con.execute(
                    f"""
                    SELECT count(*)
                    FROM read_json(
                        '{rev_sql}',
                        format='newline_delimited',
                        columns={{'parent_asin': 'VARCHAR'}}
                    )
                    """
                ).fetchone()[0]
            )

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
                INNER JOIN (SELECT parent_asin FROM meta_jogos) AS m
                    ON r.parent_asin = m.parent_asin
                """
            )

            reviews_jogos_antes_dedup = int(
                con.execute("SELECT count(*) FROM reviews_jogos_brutas").fetchone()[0]
            )

            consultas_test_antes_dedup_ate_corte = int(
                con.execute(
                    """
                    SELECT count(*)
                    FROM reviews_jogos_brutas
                    WHERE timestamp >= ?
                      AND timestamp < ?
                      AND length(texto) >= ?
                      AND nota >= ?
                    """,
                    [
                        config.TS_FIM_VAL,
                        config.TS_FIM_TESTE,
                        config.TAMANHO_MIN_CONSULTA,
                        config.NOTA_MIN_RELEVANTE,
                    ],
                ).fetchone()[0]
            )

            # 3. Deduplicação: remover apenas texto repetido por (user_id, parent_asin, texto),
            # mantendo a de menor timestamp (desempate: menor nota, depois asin para determinismo),
            # ANTES da divisão temporal e dos filtros de consulta.
            con.execute(
                """
                CREATE TABLE reviews_jogos_dedup AS
                SELECT
                    user_id,
                    parent_asin,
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

            # Verificação de integridade: nenhuma chave (user_id, parent_asin, texto) repetida.
            duplicatas_chave_apos_dedup = int(
                con.execute(
                    """
                    SELECT count(*) FROM (
                        SELECT user_id, parent_asin, texto
                        FROM reviews_jogos_dedup
                        GROUP BY 1, 2, 3
                        HAVING count(*) > 1
                    )
                    """
                ).fetchone()[0]
            )
            if duplicatas_chave_apos_dedup != 0:
                raise RuntimeError(
                    f"Erro de integridade: restaram {duplicatas_chave_apos_dedup} chaves duplicadas após deduplicação."
                )

            # 4. Contagens por split (pós-deduplicação)
            (
                reviews_jogos_treino,
                reviews_jogos_val,
                reviews_jogos_test_completo,
                reviews_jogos_test_ate_corte,
                reviews_jogos_descartadas_pos_corte,
                consultas_test_completo_depois_dedup,
            ) = [
                int(x)
                for x in con.execute(
                    """
                    SELECT
                        count(*) FILTER (WHERE timestamp < ?),
                        count(*) FILTER (WHERE timestamp >= ? AND timestamp < ?),
                        count(*) FILTER (WHERE timestamp >= ?),
                        count(*) FILTER (WHERE timestamp >= ? AND timestamp < ?),
                        count(*) FILTER (WHERE timestamp >= ?),
                        count(*) FILTER (
                            WHERE timestamp >= ?
                              AND length(texto) >= ?
                              AND nota >= ?
                        )
                    FROM reviews_jogos_dedup
                    """,
                    [
                        config.TS_FIM_TREINO,
                        config.TS_FIM_TREINO,
                        config.TS_FIM_VAL,
                        config.TS_FIM_VAL,
                        config.TS_FIM_VAL,
                        config.TS_FIM_TESTE,
                        config.TS_FIM_TESTE,
                        config.TS_FIM_VAL,
                        config.TAMANHO_MIN_CONSULTA,
                        config.NOTA_MIN_RELEVANTE,
                    ],
                ).fetchone()
            ]

            # 5. Estatísticas de treino por jogo (exclusivamente treino pós-dedup)
            con.execute(
                """
                CREATE TABLE stats_treino AS
                SELECT
                    parent_asin,
                    CAST(count(*) AS BIGINT) AS n_reviews_treino,
                    AVG(CAST(nota AS DOUBLE)) AS nota_media_treino
                FROM reviews_jogos_dedup
                WHERE timestamp < ?
                GROUP BY parent_asin
                """,
                [config.TS_FIM_TREINO],
            )

            # 6. Monta catalogo.parquet
            df_meta = con.execute(
                """
                SELECT
                    m.parent_asin,
                    m.title,
                    m.features,
                    m.description,
                    m.price,
                    m.images,
                    s.nota_media_treino,
                    coalesce(s.n_reviews_treino, 0) AS n_reviews_treino
                FROM meta_jogos AS m
                LEFT JOIN stats_treino AS s
                    ON m.parent_asin = s.parent_asin
                ORDER BY m.parent_asin ASC
                """
            ).df()

            titulos: list[str] = []
            textos: list[str] = []
            imagens: list[str | None] = []
            precos: list[float | None] = []
            jogos_sem_titulo = 0
            jogos_sem_texto = 0
            jogos_com_imagem = 0
            jogos_com_preco = 0
            jogos_preco_nao_numerico = 0

            for row in df_meta.itertuples(index=False):
                titulo = limpar_html(row.title) if isinstance(row.title, str) else ""
                if not titulo:
                    jogos_sem_titulo += 1
                texto = _montar_texto_catalogo(titulo, row.features, row.description)
                if not texto:
                    jogos_sem_texto += 1
                img = _extrair_imagem(row.images)
                if img is not None:
                    jogos_com_imagem += 1
                preco, nao_num = _converter_preco(row.price)
                if preco is not None:
                    jogos_com_preco += 1
                elif nao_num:
                    jogos_preco_nao_numerico += 1

                titulos.append(titulo)
                textos.append(texto)
                imagens.append(img)
                precos.append(preco)

            df_catalogo = pd.DataFrame(
                {
                    "parent_asin": df_meta["parent_asin"].astype("string"),
                    "titulo": pd.Series(titulos, dtype="string"),
                    "texto": pd.Series(textos, dtype="string"),
                    "imagem": pd.Series(imagens, dtype="string"),
                    "preco": pd.Series(precos, dtype="float64"),
                    "nota_media_treino": pd.to_numeric(
                        df_meta["nota_media_treino"], errors="coerce"
                    ).astype("float64"),
                    "n_reviews_treino": df_meta["n_reviews_treino"].astype("int64"),
                }
            )

            # Mapa de títulos limpos para calcular cita_titulo de forma consistente e rápida.
            titulos_limpos = {
                asin: limpar_titulo(tit)
                for asin, tit in zip(df_catalogo["parent_asin"].tolist(), titulos)
            }

            # 7. Monta popularidade.parquet (somente n_treino > 0, desempate por parent_asin)
            df_pop = con.execute(
                """
                SELECT
                    parent_asin,
                    n_reviews_treino AS n_treino,
                    CAST(
                        row_number() OVER (
                            ORDER BY n_reviews_treino DESC, parent_asin ASC
                        ) AS BIGINT
                    ) AS posicao
                FROM stats_treino
                WHERE n_reviews_treino > 0
                ORDER BY n_treino DESC, parent_asin ASC
                """
            ).df()
            df_popularidade = pd.DataFrame(
                {
                    "parent_asin": df_pop["parent_asin"].astype("string"),
                    "n_treino": df_pop["n_treino"].astype("int64"),
                    "posicao": df_pop["posicao"].astype("int64"),
                }
            )

            # 8. Monta consultas_val.parquet e consultas_test.parquet
            # Ordenação estritamente única (timestamp, parent_asin, user_id, texto)
            # garante query_id 100% determinístico entre execuções.
            sql_consultas = """
                SELECT
                    r.texto,
                    r.parent_asin,
                    r.nota,
                    r.timestamp,
                    (coalesce(s.n_reviews_treino, 0) = 0) AS item_novo
                FROM reviews_jogos_dedup AS r
                LEFT JOIN stats_treino AS s
                    ON r.parent_asin = s.parent_asin
                WHERE r.timestamp >= ?
                  AND r.timestamp < ?
                  AND length(r.texto) >= ?
                  AND r.nota >= ?
                ORDER BY r.timestamp ASC, r.parent_asin ASC, r.user_id ASC, r.texto ASC
            """

            df_val_bruto = con.execute(
                sql_consultas,
                [
                    config.TS_FIM_TREINO,
                    config.TS_FIM_VAL,
                    config.TAMANHO_MIN_CONSULTA,
                    config.NOTA_MIN_RELEVANTE,
                ],
            ).df()
            df_consultas_val = _construir_consultas_split(df_val_bruto, "val", titulos_limpos)

            df_test_bruto = con.execute(
                sql_consultas,
                [
                    config.TS_FIM_VAL,
                    config.TS_FIM_TESTE,
                    config.TAMANHO_MIN_CONSULTA,
                    config.NOTA_MIN_RELEVANTE,
                ],
            ).df()
            df_consultas_test = _construir_consultas_split(df_test_bruto, "test", titulos_limpos)

            # 9. Medição auxiliar para comparação com o diário: % de reviews do teste completo
            # (pós-deduplicação, todas as notas e tamanhos, texto limpo de HTML) que citam o título.
            df_test_completo = con.execute(
                """
                SELECT parent_asin, texto
                FROM reviews_jogos_dedup
                WHERE timestamp >= ?
                """,
                [config.TS_FIM_VAL],
            ).df()
            df_test_completo["texto"] = [
                limpar_html(t) for t in df_test_completo["texto"].tolist()
            ]
            reviews_test_completo_cita_titulo = int(
                _marcar_cita_titulo(df_test_completo, titulos_limpos).sum()
            )
            pct_reviews_test_completo_cita_titulo = (
                100.0 * reviews_test_completo_cita_titulo / reviews_jogos_test_completo
                if reviews_jogos_test_completo
                else 0.0
            )
        finally:
            con.close()

    # 10. Gravação dos arquivos Parquet
    caminhos = {
        "catalogo": raiz_saida / "catalogo.parquet",
        "popularidade": raiz_saida / "popularidade.parquet",
        "consultas_val": raiz_saida / "consultas_val.parquet",
        "consultas_test": raiz_saida / "consultas_test.parquet",
    }
    df_catalogo.to_parquet(caminhos["catalogo"], index=False)
    df_popularidade.to_parquet(caminhos["popularidade"], index=False)
    df_consultas_val.to_parquet(caminhos["consultas_val"], index=False)
    df_consultas_test.to_parquet(caminhos["consultas_test"], index=False)

    # 11. Validação rigorosa contra src.contratos antes de retornar
    validar_parquet(caminhos["catalogo"], "catalogo")
    validar_parquet(caminhos["popularidade"], "popularidade")
    validar_parquet(caminhos["consultas_val"], "consultas")
    validar_parquet(caminhos["consultas_test"], "consultas")

    relatorio = RelatorioGeracao(
        itens_meta_total=itens_meta_total,
        itens_catalogo_jogos=itens_catalogo_jogos,
        jogos_sem_titulo=jogos_sem_titulo,
        jogos_sem_texto=jogos_sem_texto,
        jogos_com_imagem=jogos_com_imagem,
        jogos_com_preco=jogos_com_preco,
        jogos_preco_nao_numerico=jogos_preco_nao_numerico,
        reviews_brutas_total=reviews_brutas_total,
        reviews_jogos_antes_dedup=reviews_jogos_antes_dedup,
        reviews_jogos_depois_dedup=reviews_jogos_depois_dedup,
        reviews_jogos_removidas_dedup=reviews_jogos_removidas_dedup,
        reviews_jogos_treino=reviews_jogos_treino,
        reviews_jogos_val=reviews_jogos_val,
        reviews_jogos_test_completo=reviews_jogos_test_completo,
        reviews_jogos_test_ate_corte=reviews_jogos_test_ate_corte,
        reviews_jogos_descartadas_pos_corte=reviews_jogos_descartadas_pos_corte,
        consultas_val=len(df_consultas_val),
        consultas_val_item_novo=int(df_consultas_val["item_novo"].sum()),
        consultas_val_cita_titulo=int(df_consultas_val["cita_titulo"].sum()),
        consultas_val_menor_100_pos_html=int(
            (df_consultas_val["texto"].str.len() < config.TAMANHO_MIN_CONSULTA).sum()
        ),
        consultas_test_antes_dedup_ate_corte=consultas_test_antes_dedup_ate_corte,
        consultas_test_completo_depois_dedup=consultas_test_completo_depois_dedup,
        consultas_test=len(df_consultas_test),
        consultas_test_item_novo=int(df_consultas_test["item_novo"].sum()),
        consultas_test_cita_titulo=int(df_consultas_test["cita_titulo"].sum()),
        consultas_test_menor_100_pos_html=int(
            (df_consultas_test["texto"].str.len() < config.TAMANHO_MIN_CONSULTA).sum()
        ),
        reviews_test_completo_cita_titulo=reviews_test_completo_cita_titulo,
        pct_reviews_test_completo_cita_titulo=round(pct_reviews_test_completo_cita_titulo, 2),
        jogos_popularidade=len(df_popularidade),
        duplicatas_chave_apos_dedup=duplicatas_chave_apos_dedup,
        tempo_segundos=round(time.perf_counter() - inicio, 2),
    )

    return caminhos, relatorio


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera os arquivos base (catálogo, popularidade e consultas) a partir dos JSONL brutos."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Diretório com meta_Video_Games.jsonl e Video_Games.jsonl (padrão: config.RAW).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Diretório de saída dos Parquets (padrão: config.ARTEFATOS).",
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
        help="Também imprime o relatório de contagens em JSON.",
    )
    args = parser.parse_args(argv)

    caminhos, relatorio = gerar_arquivos_base(
        dir_raw=args.raw,
        dir_saida=args.saida,
        memory_limit=args.memory_limit,
    )
    print(relatorio.resumo_texto())
    print("\nArquivos validados e gravados:")
    for nome, caminho in caminhos.items():
        print(f"  - {nome}: {caminho}")
    if args.saida_json:
        print("\n" + json.dumps(asdict(relatorio), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
