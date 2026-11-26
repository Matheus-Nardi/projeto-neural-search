"""Consultas que respondem aos comentários da professora no Documento de Escopo (13/11/2026).

Comentário 2: "12,7% de nota 1 é uma porcentagem considerável, o que avaliar disso?"
Comentário 3: "e por que não classificar [os 12,6 mil itens sem categoria]?"

Uso: .venv/bin/python scripts/consultas_comentarios_professora.py   (~2 min, base completa)
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
T1, T2 = 1628643414042, 1658002729837  # split oficial

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 60)

con = duckdb.connect()
con.execute("SET memory_limit='5GB'")

# Metadados: tipo do item a partir do último nível da categoria
con.execute(f"""
CREATE TABLE m AS
SELECT parent_asin, title,
       CASE WHEN categories IS NULL OR len(categories) = 0 THEN 'sem categoria'
            WHEN categories[-1] = 'Games' THEN 'jogo'
            ELSE 'acessório/hardware/outro' END AS tipo,
       categories[-1] AS cat_folha,
       json_extract_string(details, '$."Type of item"') AS type_of_item,
       len(description) = 0 AND len(features) = 0 AS so_titulo
FROM read_json('{RAW / "meta_Video_Games.jsonl"}', format='newline_delimited',
     maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','title':'VARCHAR','categories':'VARCHAR[]',
               'description':'VARCHAR[]','features':'VARCHAR[]','details':'JSON'}})
""")

# Reviews: o texto não é guardado, só flags de assunto calculadas na leitura
con.execute(f"""
CREATE TABLE r AS
SELECT parent_asin, rating, verified_purchase AS verif, timestamp AS t,
       length(text) AS n_chars,
       CASE WHEN timestamp < {T1} THEN '1 treino' WHEN timestamp < {T2} THEN '2 validação'
            ELSE '3 teste' END AS janela,
       regexp_matches(lower(text), 'broke|broken|stopped working|(does ?n.?t|did ?n.?t|does not|did not|wo ?n.?t|will not) (work|turn on|charge|connect)|not working|defective|dead on arrival|\\bdoa\\b|faulty|fell apart') AS f_defeito,
       regexp_matches(lower(text), 'shipping|shipped|never (arrived|received|came)|arrived|package|packaging|seller|refund|returned|return it|delivery|delivered') AS f_entrega,
       regexp_matches(lower(text), '\\bcode\\b|download|account|activation|activate|\\bsteam\\b|\\borigin\\b|uplay|\\bdrm\\b|install') AS f_digital,
       regexp_matches(lower(text), 'boring|gameplay|story|storyline|graphics|microtransaction|pay to win|buggy|\\bbugs\\b|glitch|crash|servers?\\b|multiplayer|campaign|level design') AS f_jogo
FROM read_json('{RAW / "Video_Games.jsonl"}', format='newline_delimited',
     columns={{'parent_asin':'VARCHAR','rating':'DOUBLE','verified_purchase':'BOOLEAN',
               'timestamp':'BIGINT','text':'VARCHAR'}})
""")
con.execute("CREATE TABLE rm AS SELECT r.*, m.tipo, m.cat_folha FROM r JOIN m USING (parent_asin)")


def q(titulo, sql):
    print(f"\n=== {titulo} ===")
    print(con.sql(sql).df().to_string(index=False))


# ---------------------------------------------------------------- Comentário 2
q("Nota 1: total", """
SELECT count(*) reviews, count(*) FILTER (rating = 1) nota1,
       round(100.0 * count(*) FILTER (rating = 1) / count(*), 1) pct_nota1,
       round(100.0 * count(*) FILTER (rating <= 2) / count(*), 1) pct_nota_le2
FROM rm""")

q("Nota 1 por tipo de item", """
SELECT tipo, count(*) reviews,
       round(100.0 * count(*) FILTER (rating = 1) / count(*), 1) pct_nota1_no_tipo,
       round(100.0 * count(*) FILTER (rating = 1) / sum(count(*) FILTER (rating = 1)) OVER (), 1) pct_das_nota1
FROM rm GROUP BY 1 ORDER BY 1""")

q("Nota 1 nas folhas de categoria com mais reviews", """
SELECT coalesce(cat_folha, '(sem categoria)') cat_folha, count(*) reviews,
       round(100.0 * count(*) FILTER (rating = 1) / count(*), 1) pct_nota1
FROM rm GROUP BY 1 HAVING count(*) >= 50000 ORDER BY pct_nota1 DESC""")

q("Nota 1 por compra verificada", """
SELECT verif, count(*) reviews, round(100.0 * count(*) FILTER (rating = 1) / count(*), 1) pct_nota1
FROM rm GROUP BY 1 ORDER BY 1""")

q("Nota 1 por janela do split oficial (todos os itens / só jogos)", """
SELECT janela,
       round(100.0 * count(*) FILTER (rating = 1) / count(*), 1) pct_nota1_todos,
       round(100.0 * count(*) FILTER (rating = 1 AND tipo = 'jogo') / count(*) FILTER (tipo = 'jogo'), 1) pct_nota1_jogos
FROM rm GROUP BY 1 ORDER BY 1""")

q("Nota 1 por ano (só jogos)", """
SELECT year(make_timestamp(t * 1000)) ano, count(*) reviews,
       round(100.0 * count(*) FILTER (rating = 1) / count(*), 1) pct_nota1
FROM rm WHERE tipo = 'jogo' AND year(make_timestamp(t * 1000)) >= 2010 GROUP BY 1 ORDER BY 1""")

q("Assunto das reviews (palavras-chave, não exclusivas): nota 1 contra nota 4-5, só jogos", """
SELECT CASE WHEN rating = 1 THEN 'nota 1' ELSE 'nota 4-5' END grupo, count(*) reviews,
       round(100.0 * avg(f_defeito::INT), 1) pct_defeito,
       round(100.0 * avg(f_entrega::INT), 1) pct_entrega_vendedor,
       round(100.0 * avg(f_digital::INT), 1) pct_codigo_conta,
       round(100.0 * avg(f_jogo::INT), 1) pct_conteudo_jogo,
       round(100.0 * avg((NOT (f_defeito OR f_entrega OR f_digital OR f_jogo))::INT), 1) pct_nenhum
FROM rm WHERE tipo = 'jogo' AND (rating = 1 OR rating >= 4) GROUP BY 1 ORDER BY 1""")

q("Mesmo recorte, acessórios/hardware", """
SELECT CASE WHEN rating = 1 THEN 'nota 1' ELSE 'nota 4-5' END grupo, count(*) reviews,
       round(100.0 * avg(f_defeito::INT), 1) pct_defeito,
       round(100.0 * avg(f_entrega::INT), 1) pct_entrega_vendedor,
       round(100.0 * avg(f_digital::INT), 1) pct_codigo_conta,
       round(100.0 * avg(f_jogo::INT), 1) pct_conteudo_jogo
FROM rm WHERE tipo = 'acessório/hardware/outro' AND (rating = 1 OR rating >= 4) GROUP BY 1 ORDER BY 1""")

q("Pool de consultas (jogos, teste, >= 100 caracteres): distribuição de notas", """
SELECT rating, count(*) reviews, round(100.0 * count(*) / sum(count(*)) OVER (), 1) pct
FROM rm WHERE tipo = 'jogo' AND janela = '3 teste' AND n_chars >= 100 GROUP BY 1 ORDER BY 1""")

q("Jogos com nota 1: quantos itens têm pelo menos uma, e quantos são 'odiados' (>= 30% de nota 1, >= 20 reviews)", """
WITH por_item AS (
  SELECT parent_asin, count(*) n, avg((rating = 1)::INT) p1 FROM rm WHERE tipo = 'jogo' GROUP BY 1)
SELECT count(*) itens, count(*) FILTER (p1 > 0) com_alguma_nota1,
       count(*) FILTER (n >= 20) itens_20mais,
       count(*) FILTER (n >= 20 AND p1 >= 0.3) odiados_20mais
FROM por_item""")

# ---------------------------------------------------------------- Comentário 3
q("Itens sem categoria: peso no catálogo e nas reviews", """
SELECT tipo, count(DISTINCT parent_asin) itens, count(*) reviews,
       round(100.0 * count(*) / sum(count(*)) OVER (), 1) pct_reviews,
       count(*) FILTER (janela = '3 teste') reviews_teste
FROM rm GROUP BY 1 ORDER BY 1""")

q("Itens sem categoria: só título?", """
SELECT count(*) itens, count(*) FILTER (so_titulo) so_titulo,
       round(100.0 * count(*) FILTER (so_titulo) / count(*), 1) pct_so_titulo
FROM m WHERE tipo = 'sem categoria'""")

q("Campo details.'Type of item' nos itens sem categoria", """
SELECT coalesce(type_of_item, '(ausente)') type_of_item, count(*) itens
FROM m WHERE tipo = 'sem categoria' GROUP BY 1 ORDER BY 2 DESC LIMIT 12""")

q("'Type of item' contra categoria nos itens COM categoria (o campo serve de rótulo?)", """
SELECT coalesce(type_of_item, '(ausente)') type_of_item,
       count(*) FILTER (tipo = 'jogo') jogo, count(*) FILTER (tipo = 'acessório/hardware/outro') outro
FROM m WHERE tipo <> 'sem categoria' GROUP BY 1 ORDER BY jogo + outro DESC LIMIT 12""")
