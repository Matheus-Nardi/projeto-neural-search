"""Classifica os itens sem categoria em jogo / não jogo, só pelo título (comentário 3 da professora).

Classificador: TF-IDF de n-gramas de caracteres + regressão logística.
Não usa nenhum modelo de embedding da comparação (MiniLM, BLaIR), para não favorecer nenhum deles.

1. Valida nos mesmos 600 itens com categoria do teste anterior (mesma semente) -> compara com k-NN 94,2%.
2. Aplica nos 12,6 mil itens sem categoria e estima quantos são jogos (com correção pela taxa de erro).
3. Mede quanto os itens previstos como jogo somariam ao pool de consultas do teste.

Uso: .venv/bin/python scripts/classificacao_semcat.py raw
"""
import sys
import duckdb
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RAW = sys.argv[1]
N_TESTE, SEED = 300, 42
T2 = 1658002729837
LIMIAR = 0.5

con = duckdb.connect()
con.execute("SET memory_limit='5GB'")
df = con.sql(f"""
SELECT parent_asin, title,
       CASE WHEN categories IS NULL OR len(categories)=0 THEN NULL
            WHEN categories[-1]='Games' THEN 1 ELSE 0 END AS jogo
FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited', maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','title':'VARCHAR','categories':'VARCHAR[]'}})
WHERE title IS NOT NULL AND length(title) > 0""").df()

# Mesmo sorteio de scripts/teste_classificacao_jogo.py
rot = df[df.jogo.notna()].sample(frac=1, random_state=SEED)
teste = pd.concat([rot[rot.jogo == 1].head(N_TESTE), rot[rot.jogo == 0].head(N_TESTE)])
treino = rot.drop(teste.index)  # todos os demais rotulados (o k-NN usou 20 mil)
semcat = df[df.jogo.isna()].copy()
print(f"treino: {len(treino)} (jogo = {treino.jogo.mean():.1%}) | teste: {len(teste)} (50/50) | sem categoria: {len(semcat)}")

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True)
X_tr = vec.fit_transform(treino.title)
clf = LogisticRegression(max_iter=2000, C=4.0)
clf.fit(X_tr, treino.jogo.astype(int))

# ---------------- 1. Validação
y = teste.jogo.astype(int).values
p_te = clf.predict_proba(vec.transform(teste.title))[:, 1]
pred = (p_te >= LIMIAR).astype(int)
print(f"\n### TF-IDF char + regressão logística: acurácia {accuracy_score(y, pred):.3f} (k-NN MiniLM: 0.942)")
print(classification_report(y, pred, target_names=["não jogo", "jogo"], digits=3))
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
sens, espec = tp / (tp + fn), tn / (tn + fp)
print(f"sensibilidade (jogos reconhecidos): {sens:.3f} | especificidade (não jogos reconhecidos): {espec:.3f}")
print("Erros:")
for t, yy, pp in zip(teste.title, y, p_te):
    if (pp >= LIMIAR) != yy:
        print(f"  real={'jogo' if yy else 'não '} p={pp:.2f} | {t[:95]}")

# ---------------- 2. Itens sem categoria
semcat["p"] = clf.predict_proba(vec.transform(semcat.title))[:, 1]
semcat["prev_jogo"] = semcat.p >= LIMIAR
obs = semcat.prev_jogo.mean()
# Correção de Rogan-Gladen: desconta falsos positivos e falsos negativos medidos na validação
corr = (obs + espec - 1) / (sens + espec - 1)
print(f"\n### Itens sem categoria previstos como jogo: {semcat.prev_jogo.sum()} de {len(semcat)} ({obs:.1%})")
print(f"estimativa corrigida pela taxa de erro: {min(max(corr, 0), 1):.1%}")
faixas = pd.cut(semcat.p, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True).value_counts().sort_index()
print("distribuição da probabilidade de ser jogo:")
print(faixas.to_string())

amostra = semcat.sample(30, random_state=SEED).sort_values("p")
print("\nAmostra para conferir a olho (p = probabilidade de ser jogo):")
for _, r in amostra.iterrows():
    print(f"  p={r.p:.2f} {'JOGO' if r.prev_jogo else 'não ':4} | {r.title[:95]}")

# ---------------- 3. Peso no pool de consultas do teste
con.register("semcat", semcat[["parent_asin", "prev_jogo", "p"]])
print("\n### Pool de consultas do teste (>= 100 caracteres, nota >= 4) vindo de itens sem categoria")
print(con.sql(f"""
SELECT s.prev_jogo, count(*) AS consultas, count(DISTINCT r.parent_asin) AS itens_alvo
FROM read_json('{RAW}/Video_Games.jsonl', format='newline_delimited',
     columns={{'parent_asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT','text':'VARCHAR'}}) r
JOIN semcat s USING (parent_asin)
WHERE r.timestamp >= {T2} AND length(r.text) >= 100 AND r.rating >= 4
GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
print("(referência: pool dos jogos com categoria = 14.726 consultas, 4.300 itens)")
