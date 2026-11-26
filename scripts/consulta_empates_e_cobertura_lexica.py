"""Empates de score com o jogo correto e consultas que nenhum léxico resolve (validação)."""
import duckdb

from src import config

c = duckdb.connect()
c.sql("SET memory_limit='5GB'")
consultas = f"'{config.ARTEFATOS}/consultas_val.parquet'"

for metodo in ("bm25", "tfidf"):
    res = f"'{config.ARTEFATOS}/resultados/{metodo}_val.parquet'"
    linha = c.sql(f"""
        with g as (
            select r.query_id, r.posicao, r.score
            from {res} r join {consultas} q using (query_id, parent_asin)),
        e as (
            select g.query_id, g.posicao, count(*) - 1 as gemeos, min(r.posicao) as melhor
            from g join {res} r on r.query_id = g.query_id and abs(r.score - g.score) < 1e-6
            group by all)
        select count(*) as achados_top100,
               count(*) filter (gemeos > 0) as com_empate,
               count(*) filter (posicao <= 10) as achados_top10,
               count(*) filter (posicao <= 10 and gemeos > 0) as com_empate_top10,
               count(*) filter (melhor < posicao) as empatado_acima
        from e""").df().to_dict("records")[0]
    print(metodo, linha)

total, nenhum = c.sql(f"""
    select count(*), count(*) filter (not exists (
        select 1 from read_parquet([
            '{config.ARTEFATOS}/resultados/bm25_val.parquet',
            '{config.ARTEFATOS}/resultados/tfidf_val.parquet']) r
        where r.query_id = q.query_id and r.parent_asin = q.parent_asin))
    from {consultas} q""").fetchall()[0]
print(f"nem BM25 nem TF-IDF no top 100: {nenhum} de {total} ({nenhum / total:.1%})")
