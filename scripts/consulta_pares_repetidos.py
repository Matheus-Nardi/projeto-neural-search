"""Pares usuário-jogo repetidos: cópias x textos diferentes, e efeito de cada regra nas consultas de teste.

Uso: .venv/bin/python scripts/consulta_pares_repetidos.py raw   (base completa)
"""
import sys
import duckdb
RAW = sys.argv[1]
T1, T2, CORTE = 1628643414042, 1658002729837, 1680307200000
con = duckdb.connect(); con.execute("SET memory_limit='5GB'")
con.execute(f"""CREATE TABLE m AS SELECT parent_asin FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited',
 maximum_object_size=50000000, columns={{'parent_asin':'VARCHAR','categories':'VARCHAR[]'}})
 WHERE len(categories)>0 AND categories[-1]='Games'""")
con.execute(f"""CREATE TABLE r AS SELECT user_id u, parent_asin p, asin a, rating n, timestamp t, md5(coalesce(text,'')) h, length(text) c
 FROM read_json('{RAW}/Video_Games.jsonl', format='newline_delimited',
 columns={{'user_id':'VARCHAR','parent_asin':'VARCHAR','asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT','text':'VARCHAR'}})""")
con.execute(f"""CREATE TABLE g AS SELECT u,p,count(*) q, count(DISTINCT h) textos, count(DISTINCT a) variantes, count(DISTINCT t) datas,
 count(DISTINCT CASE WHEN t<{T1} THEN 1 WHEN t<{T2} THEN 2 ELSE 3 END) splits, p IN (SELECT parent_asin FROM m) jogo
 FROM r GROUP BY u,p HAVING count(*)>1""")

j = "p IN (SELECT parent_asin FROM m)"
print("total de pares de jogos:", con.sql(f"SELECT count(*) FROM (SELECT DISTINCT u,p FROM r WHERE {j})").fetchall()[0][0])
con.execute("""CREATE TABLE k AS SELECT u,p, count(*) q, count(DISTINCT h) textos, count(DISTINCT n) notas, count(DISTINCT t) datas,
 count(DISTINCT a) variantes, (max(t)-min(t))/86400000.0 dias FROM r WHERE p IN (SELECT parent_asin FROM m) GROUP BY u,p HAVING count(*)>1""")
print(con.sql("""SELECT CASE WHEN textos=1 AND notas=1 AND datas=1 THEN '1 copia exata (texto, nota e data)'
 WHEN textos=1 AND notas=1 THEN '2 mesmo texto e nota, outra data'
 WHEN textos=1 THEN '3 mesmo texto, nota diferente'
 ELSE '4 textos diferentes' END tipo, count(*) pares, count(*) FILTER (notas>1) nota_mudou,
 count(*) FILTER (variantes>1) outra_variante, median(dias) mediana_dias FROM k GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
print("\n--- textos diferentes")
print(con.sql("""SELECT count(*) pares, count(*) FILTER (dias<1) menos_1_dia, count(*) FILTER (dias>=30) mais_30_dias,
 count(*) FILTER (notas>1) nota_mudou, count(*) FILTER (variantes=1) mesma_variante FROM k WHERE textos>1""").df().T.to_string())
F = f"t>={T2} AND t<{CORTE} AND c>=100 AND n>=4 AND {j}"
for nome, chave in [("sem dedup", None), ("remove texto repetido (u,p,texto)", "u,p,h"), ("primeira por par", "u,p")]:
    q = "SELECT * FROM r" if chave is None else f"SELECT * FROM r QUALIFY row_number() OVER (PARTITION BY {chave} ORDER BY t, n)=1"
    print(nome, "-> consultas de teste:", con.sql(f"SELECT count(*) FROM ({q}) WHERE {F}").fetchall()[0][0])
