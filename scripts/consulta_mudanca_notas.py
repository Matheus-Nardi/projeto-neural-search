"""Mede se a alta de nota 1 entre treino e validação/teste é geral ou muda a ordem dos itens.

Complementa scripts/consultas_comentarios_professora.py (comentário 2 da professora, 13/11/2026).
Só jogos (categories[-1] = 'Games'), split oficial.

Uso (a partir da raiz do projeto): .venv/bin/python scripts/consulta_mudanca_notas.py
"""
import duckdb
T1, T2 = 1628643414042, 1658002729837
con = duckdb.connect(); con.execute("SET memory_limit='5GB'")
con.execute("""CREATE TABLE m AS SELECT parent_asin FROM read_json('raw/meta_Video_Games.jsonl', format='newline_delimited',
 maximum_object_size=50000000, columns={'parent_asin':'VARCHAR','categories':'VARCHAR[]'}) WHERE categories[-1]='Games'""")
con.execute(f"""CREATE TABLE r AS SELECT parent_asin, rating, timestamp t, verified_purchase v,
  CASE WHEN timestamp < {T1} THEN 'treino' ELSE 'val+teste' END jan,
  regexp_matches(lower(text), '\\bcode\\b|download|account|activation|activate|\\bsteam\\b|\\borigin\\b|uplay|\\bdrm\\b|install') f_dig
 FROM read_json('raw/Video_Games.jsonl', format='newline_delimited',
  columns={{'parent_asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT','verified_purchase':'BOOLEAN','text':'VARCHAR'}})
 WHERE parent_asin IN (SELECT parent_asin FROM m)""")
con.execute("CREATE TABLE prim AS SELECT parent_asin, min(t) t0 FROM r GROUP BY 1")
def q(t, s): print(f"\n=== {t} ==="); print(con.sql(s).df().to_string(index=False))
q("Val+teste: nota 1 em itens que já existiam no treino x itens novos", f"""
SELECT CASE WHEN p.t0 < {T1} THEN 'item antigo' ELSE 'item novo' END grupo, count(*) reviews,
 round(100*avg((rating=1)::INT),1) pct_nota1
FROM r JOIN prim p USING(parent_asin) WHERE jan='val+teste' GROUP BY 1""")
q("Mesmos itens nos dois períodos (>=10 reviews em cada): correlação de ordem da nota média", """
WITH a AS (SELECT parent_asin, jan, avg(rating) nm, avg((rating=1)::INT) p1, count(*) n FROM r GROUP BY 1,2),
 b AS (SELECT x.parent_asin, x.nm nm_tr, y.nm nm_te, x.p1 p1_tr, y.p1 p1_te FROM a x JOIN a y USING(parent_asin)
       WHERE x.jan='treino' AND y.jan='val+teste' AND x.n>=10 AND y.n>=10)
SELECT count(*) itens, round(avg(nm_tr),2) nota_media_treino, round(avg(nm_te),2) nota_media_valteste,
 round(corr(nm_tr, nm_te),2) pearson,
 round(corr(rank_tr, rank_te),2) spearman,
 round(100*avg((p1_te>p1_tr)::INT),1) pct_itens_piorou
FROM (SELECT *, rank() OVER (ORDER BY nm_tr) rank_tr, rank() OVER (ORDER BY nm_te) rank_te FROM b)""")
q("Nota 1 com e sem menção a código/conta, por período", """
SELECT jan, round(100*avg((rating=1)::INT),1) pct_nota1,
 round(100*avg((rating=1 AND f_dig)::INT),1) pct_nota1_codigo_conta,
 round(100*avg((rating=1 AND NOT f_dig)::INT),1) pct_nota1_resto,
 round(100*avg(v::INT),1) pct_verificadas
FROM r GROUP BY 1 ORDER BY 1""")
