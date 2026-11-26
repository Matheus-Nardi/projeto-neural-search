"""Viabilidade: classificar item como jogo/não-jogo só pelo título.
Gabarito = itens que TÊM categoria (jogo = categories[-1]=='Games').
Compara GLiNER (zero-shot, via NER) com k-NN sobre embeddings MiniLM (supervisionado).

Precisa de pacotes que NÃO estão no requirements.txt (torch, gliner, sentence-transformers,
scikit-learn, protobuf, sentencepiece). Foi rodado num venv separado, em CPU (~8 min).
Uso: python scripts/teste_classificacao_jogo.py raw/meta_Video_Games.jsonl
"""
import sys, time
import duckdb, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, classification_report

META = sys.argv[1]
N_TESTE, N_TREINO, SEED = 300, 20000, 42

con = duckdb.connect()
df = con.sql(f"""
SELECT parent_asin, title,
       CASE WHEN categories IS NULL OR len(categories)=0 THEN NULL
            WHEN categories[-1]='Games' THEN 1 ELSE 0 END AS jogo
FROM read_json('{META}', format='newline_delimited', maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','title':'VARCHAR','categories':'VARCHAR[]'}})
WHERE title IS NOT NULL AND length(title) > 0""").df()
rot = df[df.jogo.notna()].sample(frac=1, random_state=SEED)
teste = pd.concat([rot[rot.jogo == 1].head(N_TESTE), rot[rot.jogo == 0].head(N_TESTE)])
treino = rot.drop(teste.index).head(N_TREINO)
semcat = df[df.jogo.isna()].sample(25, random_state=SEED)
y = teste.jogo.astype(int).values
print(f"teste: {len(teste)} (50/50) | treino kNN: {len(treino)} | proporção jogo no treino: {treino.jogo.mean():.2f}")

def relatorio(nome, pred, seg):
    print(f"\n### {nome}: acurácia {accuracy_score(y, pred):.3f} | {seg*1000/len(teste):.1f} ms/item")
    print(classification_report(y, pred, target_names=["não-jogo", "jogo"], digits=3))

# ---------------- GLiNER
from gliner import GLiNER
LABELS = ["video game", "gaming accessory", "game console", "computer peripheral"]
gl_preds = {}
for ckpt in ["urchade/gliner_small-v2.1", "urchade/gliner_medium-v2.1"]:
    model = GLiNER.from_pretrained(ckpt)
    def classifica(titulos):
        out, sem_entidade = [], 0
        for t in titulos:
            ents = model.predict_entities(t, LABELS, threshold=0.1)
            score = {l: 0.0 for l in LABELS}
            for e in ents:
                score[e["label"]] = max(score[e["label"]], e["score"])
            if not ents: sem_entidade += 1
            out.append((int(score["video game"] > max(score[l] for l in LABELS[1:])), ents))
        return out, sem_entidade
    t0 = time.time(); res, sem = classifica(teste.title.tolist()); seg = time.time() - t0
    pred = np.array([r[0] for r in res]); gl_preds[ckpt] = (pred, res)
    relatorio(f"GLiNER {ckpt}", pred, seg)
    print(f"títulos sem nenhuma entidade (vira não-jogo): {sem}")

# ---------------- k-NN sobre embeddings
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
t0 = time.time()
E_tr = st.encode(treino.title.tolist(), batch_size=256, normalize_embeddings=True)
seg_tr = time.time() - t0
t0 = time.time()
E_te = st.encode(teste.title.tolist(), batch_size=256, normalize_embeddings=True)
K = 10
sims = E_te @ E_tr.T                      # cosseno (vetores normalizados)
viz = np.argsort(-sims, axis=1)[:, :K]
pred_knn = (treino.jogo.values[viz].mean(axis=1) >= 0.5).astype(int)
seg = time.time() - t0
relatorio(f"k-NN (k={K}) MiniLM", pred_knn, seg)
print(f"(embedding dos {len(treino)} títulos de treino: {seg_tr:.0f} s)")

# ---------------- erros e itens sem categoria
pred_gl = gl_preds["urchade/gliner_medium-v2.1"][0]
err = teste.assign(gl=pred_gl, knn=pred_knn)
print("\nExemplos de erro do GLiNER medium:")
for _, r in err[err.gl != err.jogo].head(12).iterrows():
    print(f"  real={'jogo' if r.jogo else 'não'} | {r.title[:100]}")
print("\nExemplos de erro do k-NN:")
for _, r in err[err.knn != err.jogo].head(8).iterrows():
    print(f"  real={'jogo' if r.jogo else 'não'} | {r.title[:100]}")

print("\nItens SEM categoria (sem gabarito; olhar a olho):")
E_sc = st.encode(semcat.title.tolist(), normalize_embeddings=True)
knn_sc = (treino.jogo.values[np.argsort(-(E_sc @ E_tr.T), axis=1)[:, :K]].mean(axis=1) >= 0.5)
model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
for t, k in zip(semcat.title, knn_sc):
    ents = model.predict_entities(t, LABELS, threshold=0.1)
    sc = {l: 0.0 for l in LABELS}
    for e in ents: sc[e["label"]] = max(sc[e["label"]], e["score"])
    g = sc["video game"] > max(sc[l] for l in LABELS[1:])
    print(f"  GLiNER={'jogo' if g else 'não ':4} kNN={'jogo' if k else 'não ':4} | {t[:90]}")
