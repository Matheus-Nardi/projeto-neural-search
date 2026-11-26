"""Itens com categoria incompleta: o caminho para no nível da plataforma (ex.: "Video Games > PC"),
sem o nível "Games" que outros itens do mesmo caminho têm. O filtro categories[-1]="Games" os exclui.

Uso: .venv/bin/python scripts/consulta_categoria_incompleta.py raw   (~2 min)
"""
import sys, duckdb
RAW = sys.argv[1]
con = duckdb.connect(); con.execute("SET memory_limit='5GB'")
con.execute(f"""
CREATE TABLE m AS SELECT parent_asin, array_to_string(categories, ' > ') AS cat, categories[-1] AS folha
FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited', maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','categories':'VARCHAR[]'}})
WHERE categories IS NOT NULL AND len(categories) > 0""")
# caminho "incompleto" = existe outro item cujo caminho é esse + ' > Games'
con.execute("""CREATE TABLE prefixos AS SELECT DISTINCT left(cat, length(cat) - length(' > Games')) AS p
               FROM m WHERE folha = 'Games' AND cat LIKE '% > Games'""")
con.execute("""CREATE TABLE m2 AS SELECT m.*, CASE WHEN folha='Games' THEN 'jogo (folha Games)'
                WHEN cat IN (SELECT p FROM prefixos) THEN 'incompleta (pai de um Games)'
                ELSE 'outro' END AS grupo FROM m""")
con.execute(f"""CREATE TABLE r AS SELECT parent_asin, timestamp AS t, rating, length(text) AS n
  FROM read_json('{RAW}/Video_Games.jsonl', format='newline_delimited',
  columns={{'parent_asin':'VARCHAR','timestamp':'BIGINT','rating':'DOUBLE','text':'VARCHAR'}})""")
print(con.sql("""SELECT grupo, count(DISTINCT m2.parent_asin) itens, count(r.parent_asin) reviews,
   count(*) FILTER (r.t >= 1658002729837 AND r.n >= 100 AND r.rating >= 4) consultas_teste
   FROM m2 LEFT JOIN r USING (parent_asin) GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
print("\nCaminhos incompletos mais comuns:")
print(con.sql("SELECT cat, count(*) itens FROM m2 WHERE grupo LIKE 'incompleta%' GROUP BY 1 ORDER BY 2 DESC LIMIT 15").df().to_string(index=False))
