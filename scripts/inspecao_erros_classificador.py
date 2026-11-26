"""Categorias e exemplos dos falsos positivos / falsos negativos (TF-IDF palavra + regressão logística, teste grande).

Uso: .venv/bin/python scripts/inspecao_erros_classificador.py raw
"""
import sys, duckdb, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
RAW = sys.argv[1]
df = duckdb.sql(f"""
SELECT title, CASE WHEN categories[-1]='Games' THEN 1 ELSE 0 END AS jogo, array_to_string(categories, ' > ') AS cat
FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited', maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','title':'VARCHAR','categories':'VARCHAR[]'}})
WHERE title IS NOT NULL AND length(title) > 0 AND categories IS NOT NULL AND len(categories) > 0""").df()
rot = df.sample(frac=1, random_state=42)
t600 = pd.concat([rot[rot.jogo == 1].head(300), rot[rot.jogo == 0].head(300)])
resto = rot.drop(t600.index); tg = resto.sample(frac=0.2, random_state=42); tr = resto.drop(tg.index)
v = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
m = LogisticRegression(max_iter=2000, C=4.0).fit(v.fit_transform(tr.title), tr.jogo)
tg = tg.assign(p=m.predict_proba(v.transform(tg.title))[:, 1])
fp = tg[(tg.p >= .5) & (tg.jogo == 0)]; fn = tg[(tg.p < .5) & (tg.jogo == 1)]
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)
print(f"FP: {len(fp)} — categorias mais comuns:"); print(fp.cat.value_counts().head(12).to_string())
print("\nFP exemplos:"); print(fp.sample(15, random_state=1)[["p", "title"]].to_string(index=False))
print(f"\nFN: {len(fn)} — exemplos:"); print(fn.sample(12, random_state=1)[["p", "title"]].to_string(index=False))
