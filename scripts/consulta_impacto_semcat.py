"""Peso dos itens sem categoria em relação ao recorte de jogos (comentário 3 da professora).

Uso: .venv/bin/python scripts/consulta_impacto_semcat.py raw   (~2 min, base completa)
"""
import sys
import duckdb

RAW = sys.argv[1]
T1, T2 = 1628643414042, 1658002729837
con = duckdb.connect()
con.execute("SET memory_limit='5GB'")
con.execute(f"""
CREATE TABLE m AS
SELECT parent_asin,
       CASE WHEN categories IS NULL OR len(categories) = 0 THEN 'sem categoria'
            WHEN categories[-1] = 'Games' THEN 'jogo' ELSE 'outro' END AS tipo,
       len(description) = 0 AND len(features) = 0 AS so_titulo
FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited',
     maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','categories':'VARCHAR[]',
               'description':'VARCHAR[]','features':'VARCHAR[]'}})
""")
con.execute(f"""
CREATE TABLE r AS
SELECT parent_asin, rating, length(text) AS n, timestamp AS t,
       CASE WHEN timestamp < {T1} THEN '1 treino' WHEN timestamp < {T2} THEN '2 validação'
            ELSE '3 teste' END AS janela
FROM read_json('{RAW}/Video_Games.jsonl', format='newline_delimited',
     columns={{'parent_asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT','text':'VARCHAR'}})
""")
con.execute("CREATE TABLE rm AS SELECT r.*, m.tipo, m.so_titulo FROM r JOIN m USING (parent_asin) WHERE tipo <> 'outro'")

def q(t, sql):
    print(f"\n=== {t} ===")
    print(con.sql(sql).df().to_string(index=False))

q("Reviews por janela", """
SELECT janela, count(*) FILTER (tipo='jogo') AS jogo, count(*) FILTER (tipo='sem categoria') AS semcat
FROM rm GROUP BY 1 ORDER BY 1""")
q("Pool de consultas do teste (>=100 chars, nota>=4)", """
SELECT tipo, count(*) AS consultas, count(DISTINCT parent_asin) AS itens_alvo
FROM rm WHERE janela='3 teste' AND n>=100 AND rating>=4 GROUP BY 1""")
q("Itens: total, só título, com review no teste", """
SELECT m.tipo, count(*) AS itens, round(100*avg(so_titulo::INT),1) AS pct_so_titulo,
       count(*) FILTER (parent_asin IN (SELECT parent_asin FROM r WHERE janela='3 teste')) AS no_teste
FROM m WHERE tipo<>'outro' GROUP BY 1""")
q("Reviews por ano (% dentro do tipo)", """
SELECT year(make_timestamp(t*1000)) AS ano,
       round(100.0*count(*) FILTER (tipo='jogo')/sum(count(*) FILTER (tipo='jogo')) OVER (),1) AS jogo_pct,
       round(100.0*count(*) FILTER (tipo='sem categoria')/sum(count(*) FILTER (tipo='sem categoria')) OVER (),1) AS semcat_pct
FROM rm GROUP BY 1 HAVING ano>=2010 ORDER BY 1""")
