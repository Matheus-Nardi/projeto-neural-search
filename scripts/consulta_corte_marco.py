"""Efeito de encerrar o teste em março/2023 (fim da coleta) no pool de consultas de jogos.

Uso: .venv/bin/python scripts/consulta_corte_marco.py raw   (~2 min, base completa)
Corte: 2023-04-01 00:00 UTC (reviews de abril em diante saem do teste).
"""
import sys
import duckdb

RAW = sys.argv[1]
T2 = 1658002729837
CORTE = 1680307200000  # 2023-04-01 UTC
con = duckdb.connect()
con.execute("SET memory_limit='5GB'")
con.execute(f"""
CREATE TABLE m AS
SELECT parent_asin FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited',
     maximum_object_size=50000000, columns={{'parent_asin':'VARCHAR','categories':'VARCHAR[]'}})
WHERE categories IS NOT NULL AND len(categories) > 0 AND categories[-1] = 'Games'
""")
con.execute(f"""
CREATE TABLE r AS
SELECT parent_asin, rating, length(text) AS n, timestamp AS t
FROM read_json('{RAW}/Video_Games.jsonl', format='newline_delimited',
     columns={{'parent_asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT','text':'VARCHAR'}})
WHERE timestamp >= {T2} AND parent_asin IN (SELECT parent_asin FROM m)
""")
print(con.sql(f"""
SELECT 'teste completo' AS teste, count(*) AS reviews_jogos,
       count(*) FILTER (n>=100 AND rating>=4) AS consultas,
       count(DISTINCT parent_asin) FILTER (n>=100 AND rating>=4) AS itens_alvo
FROM r
UNION ALL
SELECT 'teste até mar/2023', count(*), count(*) FILTER (n>=100 AND rating>=4),
       count(DISTINCT parent_asin) FILTER (n>=100 AND rating>=4)
FROM r WHERE t < {CORTE}
""").df().to_string(index=False))
