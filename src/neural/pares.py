"""Gera os pares de treino do fine-tuning: (texto da review, jogo avaliado).

Regras (as mesmas das consultas, mas só no período de TREINO):
- só reviews com timestamp < TS_FIM_TREINO (o modelo nunca vê validação nem teste);
- deduplicação por (user_id, parent_asin, texto), mantendo a mais antiga;
- texto com 100 caracteres ou mais e nota >= 4;
- no máximo ``limite_por_jogo`` pares por jogo, sorteados com semente fixa
  (segura o viés de popularidade: sem isso, os jogos populares dominariam o treino);
- o documento do jogo é o mesmo texto do catálogo usado na busca (título + features + descrição).

Uso:
    python -m src.neural.pares --limite-por-jogo 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from src import config
from src.dados.texto import limpar_html

DIR_TREINO: Path = config.ARTEFATOS / "treino"


def caminho_pares(limite_por_jogo: int) -> Path:
    return DIR_TREINO / f"pares_lim{limite_por_jogo}.parquet"


def gerar_pares(limite_por_jogo: int = 10, semente: int = 42) -> pd.DataFrame:
    DIR_TREINO.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{config.DUCKDB_MEMORY_LIMIT}'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{(DIR_TREINO / 'duckdb_tmp').as_posix()}'")
    reviews = (config.RAW / "Video_Games.jsonl.gz").as_posix()
    # o catálogo entra como DataFrame: o DuckDB não acha caminhos absolutos com acento
    cat = pd.read_parquet(config.ARTEFATOS / "catalogo.parquet")[["parent_asin", "texto"]]
    cat = cat[cat["texto"].fillna("").str.strip().str.len() > 0]
    con.register("catalogo", cat[["parent_asin"]])  # o texto do jogo entra depois, no pandas (economiza memória)
    df = con.execute(
        f"""
        WITH r AS (
            SELECT user_id, parent_asin, CAST(round(rating) AS INTEGER) AS nota,
                   timestamp, coalesce(text, '') AS texto
            FROM read_json('{reviews}', format='newline_delimited',
                 columns={{'user_id':'VARCHAR','parent_asin':'VARCHAR','rating':'DOUBLE',
                           'timestamp':'BIGINT','text':'VARCHAR'}})
            WHERE timestamp < {config.TS_FIM_TREINO}
        ),
        dedup AS (
            SELECT * FROM r
            QUALIFY row_number() OVER (PARTITION BY user_id, parent_asin, texto
                                       ORDER BY timestamp, nota) = 1
        ),
        filtrado AS (
            SELECT d.*
            FROM dedup d JOIN catalogo c USING (parent_asin)
            WHERE length(d.texto) >= {config.TAMANHO_MIN_CONSULTA}
              AND d.nota >= {config.NOTA_MIN_RELEVANTE}
        )
        SELECT user_id, parent_asin, nota, timestamp, texto
        FROM filtrado
        QUALIFY row_number() OVER (
            PARTITION BY parent_asin
            ORDER BY hash(user_id || '|' || texto || '|{semente}')
        ) <= {limite_por_jogo}
        ORDER BY parent_asin, timestamp, user_id
        """
    ).df()
    # Mesma limpeza de HTML aplicada às consultas de validação e teste
    df["texto"] = [limpar_html(t) for t in df["texto"]]
    df["doc"] = df["parent_asin"].map(dict(zip(cat["parent_asin"], cat["texto"])))
    df = df[df["texto"].str.strip().str.len() > 0].reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limite-por-jogo", type=int, default=10)
    ap.add_argument("--semente", type=int, default=42)
    a = ap.parse_args(argv)
    df = gerar_pares(a.limite_por_jogo, a.semente)
    DIR_TREINO.mkdir(parents=True, exist_ok=True)
    saida = caminho_pares(a.limite_por_jogo)
    df.to_parquet(saida, index=False)
    print(f"{len(df):,} pares em {df.parent_asin.nunique():,} jogos -> {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
