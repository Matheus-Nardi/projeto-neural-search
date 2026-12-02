"""E se a busca não usar os termos exatos? (I03b, só validação, só CPU)

Parte 1 - fatias (todas as 14.595 consultas, nada é alterado): quantas palavras RARAS (em até 1% dos
jogos) a review compartilha com os metadados do jogo certo. Usa os topos de ``src.avaliacao.variacoes``.

Parte 2 - apagar termos (amostra fixa de consultas, semente 42). A mesma review é buscada em 6 versões:
  original
  sem_titulo    sem nenhuma palavra do título do jogo certo
  sem_3         sem as 3 palavras mais raras que ela compartilha com os metadados
  sem_todas     sem nenhuma palavra compartilhada com os metadados
  controle_3    sem 3 palavras sorteadas que NÃO estão nos metadados
  controle_n    sem tantas palavras NÃO compartilhadas quantas ``sem_todas`` apagou (ou todas, se faltarem)
Os controles separam "perdeu o termo exato" de "a review ficou mais curta". Só conta palavra de conteúdo
(318 stopwords ficam). Igualdade exata: plural e sinônimo sobrevivem, e é essa a pergunta.
``sem_todas`` zera por construção o BM25 só com metadados.

Parte 3 - exemplos livres (sem gabarito), em inglês sem o nome do jogo e em português.

Uso: python -m src.avaliacao.sem_termos --amostra 3000
"""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src import config
from src.avaliacao import variacoes as v
from src.avaliacao.metricas import bootstrap_ic_matriz

ART, SAIDA = config.ARTEFATOS, v.DIR / "sem_termos"
TOKEN = re.compile(v.PADRAO_PALAVRA)
FATIAS_METODOS = ("P1", "T0", "B1", "B6", "B11", "B16", "N0", "N1", "FT-A", "FT-T6", "FT-F2", "N5", "N8", "N6", "H7")
EXEMPLOS = [
    ("en", "something relaxing where I grow crops and make friends in a small village"),
    ("en", "scary survival experience with zombies and very little ammo"),
    ("en", "throwing shells at opponents while driving tiny karts"),
    ("en", "brain teasers to keep my grandma's mind sharp"),
    ("pt", "jogo legal de fazenda para jogar com amigos"),
    ("pt", "jogo de terror com zumbis e pouca munição"),
    ("pt", "corrida de carros com mundo aberto"),
    ("pt", "jogo de futebol para jogar com meu filho"),
]


def conteudo(t: str) -> list[str]:
    return [p for p in TOKEN.findall(t.lower()) if p not in ENGLISH_STOP_WORDS]


def apagar(t: str, palavras: set[str]) -> str:
    return re.sub(r"\s+", " ", TOKEN.sub(lambda m: " " if m.group(0).lower() in palavras else m.group(0), t)).strip()


def versoes(textos, metas, titulos, df: dict[str, int], rng) -> dict[str, list[str]]:
    out = {k: [] for k in ("original", "sem_titulo", "sem_3", "sem_todas", "controle_3", "controle_n")}
    for t, m, ti in zip(textos, metas, titulos):
        q = dict.fromkeys(conteudo(t))                       # distintas, na ordem
        doc = set(conteudo(m))
        comuns = sorted((p for p in q if p in doc), key=lambda p: (df.get(p, 0), p))
        outras = [p for p in q if p not in doc]
        sorteio = [outras[i] for i in rng.permutation(len(outras))]
        out["original"].append(t)
        out["sem_titulo"].append(apagar(t, set(conteudo(ti))))
        out["sem_3"].append(apagar(t, set(comuns[:3])))
        out["sem_todas"].append(apagar(t, set(comuns)))
        out["controle_3"].append(apagar(t, set(sorteio[:3])))
        out["controle_n"].append(apagar(t, set(sorteio[:len(comuns)])))
    return out


def posicoes(t: np.ndarray, alvo: np.ndarray) -> np.ndarray:
    h = t == alvo[:, None]
    return np.where(h.any(1), h.argmax(1) + 1, 0)


def series(p: np.ndarray) -> np.ndarray:
    return np.column_stack([(p > 0).astype(float), np.where((p > 0) & (p <= 10), 1 / np.log2(np.maximum(p, 1) + 1), 0.0)])


def densos(q: np.ndarray, d: np.ndarray, bonus=0.0) -> np.ndarray:
    return np.concatenate([v.top_k(q[i:i + 400] @ d.T + bonus, so_positivos=False) for i in range(0, len(q), 400)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amostra", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    SAIDA.mkdir(parents=True, exist_ok=True)
    v.preparar()
    G = v.G
    meta, val, alvo = G["campos"]["meta"], G["val"], G["alvo"]
    titulo = G["cat"]["titulo"].fillna("").astype(str).tolist()
    dfv = np.bincount(G["X"]["meta"].indices, minlength=len(G["vocab"]))
    df = {p: int(dfv[i]) for p, i in G["vocab"].items()}

    # ---------------- parte 1
    lim = 0.01 * len(meta)
    doc_set = {i: set(conteudo(meta[i])) for i in np.unique(alvo)}
    raras = np.array([sum(p in doc_set[y] and df.get(p, 0) <= lim for p in set(conteudo(t))) for t, y in zip(val["texto"], alvo)])
    quaisquer = np.array([sum(p in doc_set[y] for p in set(conteudo(t))) for t, y in zip(val["texto"], alvo)])
    faixas = {"nenhuma palavra em comum": quaisquer == 0, "em comum, mas nenhuma rara": (quaisquer > 0) & (raras == 0),
              "1 rara": raras == 1, "2 raras": raras == 2, "3 ou mais raras": raras >= 3}
    lin = []
    for id in FATIAS_METODOS:
        s = series(posicoes(v.ler_topo(id), alvo))
        for f, m in faixas.items():
            for seg, ms in (("todos", m), ("novos", m & G["novo"]), ("conhecidos", m & ~G["novo"])):
                inf, sup = bootstrap_ic_matriz(s[ms], n_bootstrap=1000, seed=42)
                lin.append(dict(metodo=id, faixa=f, segmento=seg, n=int(ms.sum()), recall100=s[ms, 0].mean(),
                                r_inf=inf[0], r_sup=sup[0], ndcg10=s[ms, 1].mean()))
    pd.DataFrame(lin).to_csv(SAIDA / "fatias.csv", index=False)
    print("parte 1 ok", {f: int(m.sum()) for f, m in faixas.items()}, flush=True)

    # ---------------- parte 2
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(val), min(a.amostra, len(val)), replace=False))
    al, tx = alvo[idx], val["texto"].iloc[idx].tolist()
    V = versoes(tx, [meta[i] for i in al], [titulo[i] for i in al], df, np.random.default_rng(7))
    cv = CountVectorizer(token_pattern=v.PADRAO_PALAVRA, stop_words=v.PARADAS, vocabulary=G["vocab"], dtype=np.float32)
    stats = {k: {"palavras_mediana": float(np.median([len(t.split()) for t in ts])),
                 "alteradas": int(sum(x != y for x, y in zip(ts, tx))), "vazias": int(sum(not t for t in ts))} for k, ts in V.items()}
    print(json.dumps(stats, ensure_ascii=False), flush=True)

    vet = {}
    for nome, mod in (("base", "BAAI/bge-m3"), ("F2", str(ART / "treino" / "rodada_F2" / "melhor"))):
        m = SentenceTransformer(mod, device="cpu")
        m.max_seq_length = 2048
        for k, ts in V.items():
            arq = SAIDA / f"q_{nome}_{k}_{a.amostra}.npy"
            if not arq.exists():
                t0 = time.time()
                np.save(arq, m.encode([t or " " for t in ts], batch_size=16, normalize_embeddings=True, convert_to_numpy=True))
                print(f"{nome} {k}: {time.time() - t0:.0f}s", flush=True)
            vet[nome, k] = np.load(arq)
        vet[nome, "exemplos"] = m.encode([t for _, t in EXEMPLOS], normalize_embeddings=True, convert_to_numpy=True)
        del m
    # conferência: mesmos vetores da exportação em GPU (fp16)
    for nome, exp in (("base", "bge"), ("F2", "bge_ft2")):
        c = (vet[nome, "original"] * v.vetores(exp)[0][idx]).sum(1)
        print(f"conferência {nome}: cosseno com a exportação mín {c.min():.4f} média {c.mean():.5f}", flush=True)
    D = {n: v.vetores(n)[1] for n in ("bge", "bge_reviews", "bge_ft2", "bge_ft2_reviews")}
    bonus = v.escolhido("N6")["alfa"] * np.log1p(G["pop"][v.escolhido("N6")["dias"]])
    pb = v.fator_pop(**v.escolhido("B15"))
    S = {}
    for k, ts in V.items():
        Q = cv.transform(ts).tocsr()
        S["B1", k] = v.bm25(v.texto("meta"), Q, 4., .6)
        S["B6", k] = v.bm25(v.texto("meta", "r10"), Q, 4., .6)
        S["B11", k] = v.bm25(v.texto("meta", "todas"), Q, **v.escolhido("B11"))
        S["B15", k] = v.bm25(v.texto("meta", "todas"), Q, **v.escolhido("B11"), mult=pb)
        b, f = vet["base", k], vet["F2", k]
        S["N0", k], S["N1", k] = densos(b, D["bge"]), densos(b, D["bge_reviews"])
        S["FT-F2", k], S["N5", k] = densos(f, D["bge_ft2"]), densos(f, D["bge_ft2_reviews"])
        S["N8", k] = densos(f, (D["bge_ft2"] + D["bge_ft2_reviews"]) / 2)
        S["N6", k] = densos(f, D["bge_ft2"], bonus)
        print("buscas", k, "ok", flush=True)
    S = {c: series(posicoes(t, al)) for c, t in S.items()}
    nv, lin = G["novo"][idx], []
    for (met, k), s in S.items():
        for seg, ms in (("todos", np.ones(len(idx), bool)), ("novos", nv), ("conhecidos", ~nv)):
            inf, sup = bootstrap_ic_matriz(s[ms], n_bootstrap=1000, seed=42)
            dif = s[ms] - S[met, "original"][ms]
            di, ds = bootstrap_ic_matriz(dif, n_bootstrap=1000, seed=42)
            lin.append(dict(metodo=met, versao=k, segmento=seg, n=int(ms.sum()), recall100=s[ms, 0].mean(), r_inf=inf[0], r_sup=sup[0],
                            ndcg10=s[ms, 1].mean(), dif_recall100=dif[:, 0].mean(), dif_inf=di[0], dif_sup=ds[0]))
    pd.DataFrame(lin).to_csv(SAIDA / "apagar.csv", index=False)
    par = []
    for k in V:
        d = S["FT-F2", k] - S["B11", k]
        i, s_ = bootstrap_ic_matriz(d, n_bootstrap=1000, seed=42)
        par.append(dict(versao=k, f2_menos_b11=d[:, 0].mean(), inf=i[0], sup=s_[0]))
    pd.DataFrame(par).to_csv(SAIDA / "f2_x_b11.csv", index=False)
    (SAIDA / "versoes.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    pd.DataFrame({"query_id": val["query_id"].iloc[idx], **V}).to_parquet(SAIDA / "consultas.parquet", index=False)

    # ---------------- parte 3
    Q = cv.transform([t for _, t in EXEMPLOS]).tocsr()
    ex = {"B1": v.bm25(v.texto("meta"), Q, 4., .6), "B11": v.bm25(v.texto("meta", "todas"), Q, **v.escolhido("B11")),
          "N0": densos(vet["base", "exemplos"], D["bge"]), "FT-F2": densos(vet["F2", "exemplos"], D["bge_ft2"])}
    lin = [dict(idioma=EXEMPLOS[i][0], consulta=EXEMPLOS[i][1], metodo=m, posicao=p + 1, titulo=titulo[t[i, p]] if t[i, p] >= 0 else "")
           for m, t in ex.items() for i in range(len(EXEMPLOS)) for p in range(5)]
    pd.DataFrame(lin).to_csv(SAIDA / "exemplos.csv", index=False)
    print("FIM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
