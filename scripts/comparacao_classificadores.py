"""Compara algoritmos para classificar item em jogo / não jogo pelo título (comentário 3 da professora).

Dois conjuntos de teste:
- "600": os mesmos 300 jogos + 300 não jogos de scripts/teste_classificacao_jogo.py (compara com GLiNER e k-NN MiniLM).
- "grande": 20% dos demais itens rotulados, na proporção natural (~37% jogos). Margem de erro bem menor.

Embeddings (MiniLM) não entram aqui porque exigem torch. O resultado deles vem de teste_classificacao_jogo.py.
Uso: .venv/bin/python scripts/comparacao_classificadores.py raw   (~5 min)
"""
import sys
import time
import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

RAW = sys.argv[1]
SEED = 42

df = duckdb.sql(f"""
SELECT title, CASE WHEN categories[-1]='Games' THEN 1 ELSE 0 END AS jogo
FROM read_json('{RAW}/meta_Video_Games.jsonl', format='newline_delimited', maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','title':'VARCHAR','categories':'VARCHAR[]'}})
WHERE title IS NOT NULL AND length(title) > 0 AND categories IS NOT NULL AND len(categories) > 0""").df()

rot = df.sample(frac=1, random_state=SEED)
t600 = pd.concat([rot[rot.jogo == 1].head(300), rot[rot.jogo == 0].head(300)])
resto = rot.drop(t600.index)
tgrande = resto.sample(frac=0.2, random_state=SEED)
treino = resto.drop(tgrande.index)
print(f"treino: {len(treino)} | teste 600 (50/50) | teste grande: {len(tgrande)} ({tgrande.jogo.mean():.1%} jogos)\n")

vets = {
    "char": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
    "palavra": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
}
X = {}
for nome, v in vets.items():
    t0 = time.time()
    X[nome] = (v.fit_transform(treino.title), v.transform(t600.title), v.transform(tgrande.title))
    print(f"TF-IDF {nome}: {X[nome][0].shape[1]:,} dimensões ({time.time() - t0:.0f} s)")

y_tr, y6, yg = treino.jogo.values, t600.jogo.values, tgrande.jogo.values
linhas, probas = [], {}
PREV_SEMCAT = 0.28  # fração estimada de jogos entre os itens sem categoria (classificacao_semcat.py)


def metricas(y, pred):
    """Classe positiva = jogo. FP = não jogo que entraria no catálogo; FN = jogo que ficaria de fora."""
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    espec = tn / (tn + fp)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # Precisão esperada se a proporção de jogos fosse a dos itens sem categoria (~28%), e não 36,8%
    prec_sc = rec * PREV_SEMCAT / (rec * PREV_SEMCAT + (1 - espec) * (1 - PREV_SEMCAT)) if tp + fp else 0.0
    return dict(acc=(tp + tn) / len(y), prec=prec, rec=rec, f1=f1, fp=fp, fn=fn, prec_sc=prec_sc)


def registra(nome, p6, pg, seg):
    linhas.append(dict(modelo=nome, acc_600=(p6 == y6).mean(), seg=seg, **metricas(yg, pg)))


# Referência mínima: chutar sempre a classe mais comum (não jogo)
registra("chute: sempre 'não jogo'", np.zeros_like(y6), np.zeros_like(yg), 0)

modelos = [
    ("TF-IDF char + regressão logística", "char", lambda: LogisticRegression(max_iter=2000, C=4.0)),
    ("TF-IDF palavra + regressão logística", "palavra", lambda: LogisticRegression(max_iter=2000, C=4.0)),
    ("TF-IDF char + SVM linear", "char", lambda: LinearSVC(C=0.5)),
    ("TF-IDF char + Naive Bayes", "char", lambda: ComplementNB(alpha=0.3)),
    ("TF-IDF palavra + Naive Bayes", "palavra", lambda: ComplementNB(alpha=0.3)),
    ("TF-IDF palavra + árvore de decisão", "palavra", lambda: DecisionTreeClassifier(max_depth=40, random_state=SEED)),
]
for nome, rep, fab in modelos:
    Xtr, X6, Xg = X[rep]
    t0 = time.time()
    m = fab().fit(Xtr, y_tr)
    registra(nome, m.predict(X6), m.predict(Xg), time.time() - t0)
    if isinstance(m, LogisticRegression):
        probas[nome] = m.predict_proba(Xg)[:, 1]
    print(f"ok: {nome}")


def knn(Xtr, ytr, Xte, k=10, lote=2000):
    """k-NN por cosseno (TF-IDF já vem normalizado), em lotes para caber na memória."""
    out = []
    for i in range(0, Xte.shape[0], lote):
        s = (Xte[i:i + lote] @ Xtr.T).toarray()
        viz = np.argpartition(-s, k, axis=1)[:, :k]
        out.append((ytr[viz].mean(axis=1) >= 0.5).astype(int))
    return np.concatenate(out)


# Mesmo arranjo do k-NN MiniLM (k=10, 20 mil vizinhos possíveis), trocando só a representação
sub = np.random.default_rng(SEED).choice(len(y_tr), 20000, replace=False)
Xtr, X6, Xg = X["char"]
t0 = time.time()
registra("TF-IDF char + k-NN (k=10, 20 mil)", knn(Xtr[sub], y_tr[sub], X6), knn(Xtr[sub], y_tr[sub], Xg), time.time() - t0)

r = pd.DataFrame(linhas).sort_values("f1", ascending=False)
print(f"\n=== Teste grande ({len(yg)} itens: {yg.sum()} jogos, {len(yg) - yg.sum()} não jogos) | classe positiva = jogo ===")
print("FP = não jogo previsto como jogo (entraria no catálogo) | FN = jogo previsto como não jogo (ficaria de fora)")
print(f"prec@28% = precisão esperada com a proporção de jogos dos itens sem categoria\n")
print(f"{'modelo':40} {'acc':>6} {'prec':>6} {'recall':>6} {'F1':>6} {'FP':>5} {'FN':>5} {'prec@28%':>8} {'acc600':>7}")
for _, l in r.iterrows():
    print(f"{l.modelo:40} {l.acc:6.3f} {l.prec:6.3f} {l.rec:6.3f} {l.f1:6.3f} {l.fp:5d} {l.fn:5d} {l.prec_sc:8.3f} {l.acc_600:7.3f}")
print("\nReferências (teste 600, scripts/teste_classificacao_jogo.py):")
print("  MiniLM + k-NN (k=10, 20 mil): 0.942 | GLiNER medium: 0.695 | GLiNER small: 0.635")

print("\n=== Efeito do limiar (regressão logística, teste grande): acima dele, o item vira 'jogo' ===")
print(f"{'modelo':40} {'limiar':>6} {'prec':>6} {'recall':>6} {'F1':>6} {'FP':>5} {'FN':>5} {'prec@28%':>8}")
for nome, p in probas.items():
    for lim in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = metricas(yg, (p >= lim).astype(int))
        print(f"{nome:40} {lim:6.1f} {m['prec']:6.3f} {m['rec']:6.3f} {m['f1']:6.3f} {m['fp']:5d} {m['fn']:5d} {m['prec_sc']:8.3f}")
