"""Reranker em TODAS as 1ª etapas (desenho fatorial), pontuando cada par uma única vez.

A nota do cross-encoder depende só do par (review, texto do jogo), não de qual método trouxe o
jogo. Então basta pontuar a UNIÃO dos top 100 de todos os métodos e, depois, reordenar o top 100
de cada método na CPU: o resultado é idêntico a rodar o reranker separado em cada um.

Dois passos:

``candidatos``: monta a união nas 2.000 consultas da amostra fixa (mesma do ``reranker.py``)
e grava em blocos de até 100 jogos por consulta (o contrato ``resultados`` aceita posição 1-100):
``c0`` é exatamente o top 100 da F2 (dá a rodada "F2 + reranker" com antes/depois real);
``c1``, ``c2``... são o resto da união, ordenado pela melhor posição em qualquer método.

``avaliar --variante meta|reviews``: junta as notas dos blocos, reordena cada método e mede
Recall@10/100, NDCG@10 e MRR@10 (geral, novos, conhecidos e projeção no teste), com bootstrap
pareado (1.000 reamostras, semente 42, como na I03) contra o próprio método sem reranker e contra a F2.
Também mede a fusão RRF da posição da 1ª etapa com a do reranker (peso escolhido na metade A).

Uso:
    python -m src.neural.rerank_fatorial candidatos
    python -m src.neural.reranker --candidatos treino/reranker/fatorial/c0.parquet --split val --amostra 2000 --nome rr_meta_c0
    python -m src.neural.rerank_fatorial avaliar --variante meta
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.neural.reranker import amostrar_consultas

ART = config.ARTEFATOS
DIR = ART / "treino" / "reranker" / "fatorial"
TOPOS = ART / "variacoes" / "topos"
AMOSTRA = 2000
FRAC_NOVO_TESTE = 6299 / 12085          # composição do teste (docs/notas/T01.md); não lê o teste
RRF_C = 60.0
PESOS_FUSAO = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # peso do reranker; 1 - peso vai para a 1ª etapa

# id -> (descrição, origem). Origem: rodada da I03 (artefatos/variacoes/topos/<id>.npy) ou arquivo de resultados.
METODOS: dict[str, tuple[str, str]] = {
    "N0": ("BGE-M3 base", "topo"),
    "N1": ("BGE-M3 base + 10 reviews", "topo"),
    "N2": ("BGE-M3 base + popularidade", "topo"),
    "B1": ("BM25 oficial", "topo"),
    "B4": ("BM25 + peso por palavra aprendido", "topo"),
    "B6": ("BM25 + 10 reviews", "topo"),
    "B11": ("BM25 + todas as reviews", "topo"),
    "B14": ("BM25 + todas + peso aprendido", "topo"),
    "B15": ("BM25 + todas + popularidade", "topo"),
    "B16": ("BM25 + todas + peso aprendido + popularidade", "topo"),
    "FT-F2": ("F2 (BGE-M3 ajustado)", "topo"),
    "N5": ("F2, jogo com 10 reviews", "topo"),
    "N6": ("F2 + popularidade", "topo"),
    "N7": ("F2 com reviews + popularidade", "topo"),
    "N8": ("F2, média dos dois vetores", "topo"),
    "N9": ("F2_rev, jogo com 10 reviews", "resultados/bge_ft2rev_reviews_val.parquet"),
    "H1": ("RRF BM25 oficial + base", "topo"),
    "H2": ("RRF BM25 + 10 reviews + base", "topo"),
    "H3": ("RRF F2 + BM25 oficial", "topo"),
    "H4": ("RRF F2 + BM25 com todas", "topo"),
    "H5": ("RRF F2 + BM25 com todas + popularidade", "topo"),
    "H6": ("RRF F2 + F2 com 10 reviews", "topo"),
    "H7": ("RRF F2 + F2 com reviews + BM25 com todas", "topo"),
    "H8": ("RRF F2 com pop. + BM25 com todas + pop.", "topo"),
}
REFERENCIA = "FT-F2"

# rodadas acrescentadas à I03 em 02/12 (entram quando o topo existir): BM25 ajustado + 10 reviews, F2_rev só com
# metadados e a grade de híbridos "cada BM25 × cada modelo neural" (HX-<léxico>-<neural>)
LEXICOS = {"B1": "BM25 oficial", "B6": "BM25 + 10 reviews", "B4": "BM25 ajustado", "B17": "BM25 ajustado + 10 reviews"}
NEURAIS = {"N0": "base", "N1": "base + reviews", "FT-F2": "F2", "N5": "F2 + reviews", "N10": "F2_rev", "N9": "F2_rev + reviews"}
EXTRAS = {"B17": "BM25 + 10 reviews + peso aprendido", "N10": "F2_rev, só metadados"} | {
    f"HX-{l}-{n}": f"RRF {nn} + {ll}" for n, nn in NEURAIS.items() for l, ll in LEXICOS.items()}


def metodos() -> dict[str, tuple[str, str]]:
    """METODOS + as rodadas novas cujo topo já existe."""
    return METODOS | {k: (v, "topo") for k, v in EXTRAS.items() if (TOPOS / f"{k}.npy").exists()}


# ---------------------------------------------------------------- leitura
def consultas_amostra() -> pd.DataFrame:
    """As 2.000 consultas do reranker, em ordem de tempo (a metade A é a mais antiga, como na I03)."""
    cons = amostrar_consultas(pd.read_parquet(ART / "consultas_val.parquet"), AMOSTRA)
    return cons.sort_values(["timestamp", "query_id"]).reset_index(drop=True)


def ler_metodo(mid: str, amostra: set[str]) -> pd.DataFrame | None:
    """Top 100 do método nas consultas da amostra: query_id, parent_asin, posicao."""
    origem = metodos()[mid][1]
    if origem == "topo":
        t = np.load(TOPOS / f"{mid}.npy")
        ids = np.sort(pd.read_parquet(ART / "catalogo.parquet", columns=["parent_asin"])["parent_asin"].astype(str).to_numpy())
        val = pd.read_parquet(ART / "consultas_val.parquet", columns=["query_id", "timestamp"])
        qids = val.sort_values(["timestamp", "query_id"])["query_id"].astype(str).to_numpy()   # ordem da I03
        assert len(qids) == len(t), f"{mid}: {len(t)} linhas no topo, {len(qids)} consultas"
        linhas = np.where(np.isin(qids, list(amostra)))[0]
        t = t[linhas]
        df = pd.DataFrame({"query_id": np.repeat(qids[linhas], t.shape[1]), "i": t.ravel(),
                           "posicao": np.tile(np.arange(1, t.shape[1] + 1), len(linhas))})
        df = df[df["i"] >= 0]
        df["parent_asin"] = ids[df.pop("i").to_numpy()]
    else:
        p = ART / origem
        if not p.exists():
            return None
        df = pd.read_parquet(p, columns=["query_id", "parent_asin", "posicao"])
        df = df[df["query_id"].astype(str).isin(amostra)]
    df = df[df["posicao"] <= 100]
    return df.astype({"query_id": str, "parent_asin": str, "posicao": np.int64})[["query_id", "parent_asin", "posicao"]]


# ---------------------------------------------------------------- passo 1: candidatos
def candidatos(incremental: bool = False) -> None:
    """Sem ``incremental``: refaz os blocos do zero. Com ``incremental``: mantém os blocos já gravados
    (e as notas já calculadas para eles) e grava só os pares novos em blocos seguintes."""
    DIR.mkdir(parents=True, exist_ok=True)
    cons = consultas_amostra()
    amostra = set(cons["query_id"].astype(str))
    listas, usados = [], []
    for mid in metodos():
        df = ler_metodo(mid, amostra)
        if df is None:
            print(f"  {mid}: sem arquivo, fica de fora")
            continue
        usados.append(mid)
        listas.append(df.assign(metodo=mid))
    todos = pd.concat(listas, ignore_index=True)
    if incremental:
        resumo = json.loads((DIR / "candidatos.json").read_text())
        velhos = pd.concat([pd.read_parquet(DIR / f"{b}.parquet", columns=["query_id", "parent_asin"]) for b in resumo["blocos"]])
        uniao = todos.groupby(["query_id", "parent_asin"], as_index=False)["posicao"].min()
        novos = uniao.merge(velhos, how="left", indicator=True)
        novos = novos[novos["_merge"] == "left_only"].drop(columns="_merge")
        novos = novos.sort_values(["query_id", "posicao", "parent_asin"], kind="mergesort")
        rank = novos.groupby("query_id").cumcount().to_numpy()
        prox = max(int(b[1:]) for b in resumo["blocos"]) + 1
        novos = novos.assign(bloco=rank // 100 + prox, posicao=rank % 100 + 1)
        for b, g in novos.groupby("bloco"):
            g[["query_id", "parent_asin", "posicao"]].to_parquet(DIR / f"c{b}.parquet", index=False)
            resumo["blocos"][f"c{b}"] = len(g)
        resumo.update(metodos=usados, pares_metodos=len(todos), pares_unicos=len(uniao))
        (DIR / "candidatos.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
        print(json.dumps(resumo | {"pares_novos": len(novos)}, ensure_ascii=False))
        return
    # bloco 0 = top 100 da F2 com a posição real (antes/depois do reranker valem como rodada isolada)
    c0 = todos[todos["metodo"] == REFERENCIA][["query_id", "parent_asin", "posicao"]]
    uniao = todos.groupby(["query_id", "parent_asin"], as_index=False)["posicao"].min()
    resto = uniao.merge(c0[["query_id", "parent_asin"]], how="left", indicator=True)
    resto = resto[resto["_merge"] == "left_only"].drop(columns="_merge")
    resto = resto.sort_values(["query_id", "posicao", "parent_asin"], kind="mergesort")
    rank = resto.groupby("query_id").cumcount().to_numpy()
    resto = resto.assign(bloco=rank // 100 + 1, posicao=rank % 100 + 1)
    for f in DIR.glob("c*.parquet"):
        f.unlink()
    c0.to_parquet(DIR / "c0.parquet", index=False)
    blocos = {"c0": len(c0)}
    for b, g in resto.groupby("bloco"):
        g[["query_id", "parent_asin", "posicao"]].to_parquet(DIR / f"c{b}.parquet", index=False)
        blocos[f"c{b}"] = len(g)
    resumo = {"metodos": usados, "n_consultas": len(amostra), "pares_metodos": len(todos),
              "pares_unicos": len(uniao), "blocos": blocos}
    (DIR / "candidatos.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(json.dumps(resumo, ensure_ascii=False))


# ---------------------------------------------------------------- passo 2: avaliar
def ler_notas(variante: str) -> pd.DataFrame:
    blocos = json.loads((DIR / "candidatos.json").read_text())["blocos"]
    partes, faltam = [], []
    for b in blocos:
        p = ART / "treino" / "reranker" / f"rr_{variante}_{b}_val_amostra{AMOSTRA}_scores.parquet"
        if not p.exists():
            faltam.append(b)
            continue
        partes.append(pd.read_parquet(p, columns=["query_id", "parent_asin", "score_rr"]))
    if faltam:
        print(f"variante {variante}: blocos ainda sem nota {faltam}; os métodos que dependem deles ficam de fora")
    notas = pd.concat(partes, ignore_index=True).astype({"query_id": str, "parent_asin": str})
    assert not notas.duplicated(["query_id", "parent_asin"]).any(), "par pontuado duas vezes"
    return notas


def pos_alvo(lista: pd.DataFrame, cons: pd.DataFrame, coluna: str) -> np.ndarray:
    m = cons[["query_id", "parent_asin"]].merge(lista[["query_id", "parent_asin", coluna]], how="left")
    return m[coluna].fillna(np.inf).to_numpy(float)


def por_consulta(pos: np.ndarray) -> dict[str, np.ndarray]:
    return {"recall@10": (pos <= 10).astype(float), "recall@100": (pos <= 100).astype(float),
            "ndcg@10": np.where(pos <= 10, 1 / np.log2(pos + 1), 0.0),
            "mrr@10": np.where(pos <= 10, 1 / pos, 0.0)}


def reordenar(lista: pd.DataFrame, chave: str) -> pd.Series:
    """Nova posição dentro de cada consulta pela ``chave`` (maior primeiro; empate: posição original)."""
    o = lista.sort_values(["query_id", chave, "posicao"], ascending=[True, False, True], kind="mergesort")
    return (o.groupby("query_id").cumcount() + 1).reindex(lista.index)


def bootstrap(d: np.ndarray, n: int = 1000, semente: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(semente)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def avaliar(variante: str) -> None:
    cons = consultas_amostra().astype({"query_id": str, "parent_asin": str})
    amostra = set(cons["query_id"])
    novo = cons["item_novo"].to_numpy(bool)
    A = np.arange(len(cons)) < len(cons) // 2
    notas = ler_notas(variante)
    linhas, pq = [], {}
    for mid, (nome, _) in metodos().items():
        lista = ler_metodo(mid, amostra)
        if lista is None:
            continue
        lista = lista.merge(notas, how="left", on=["query_id", "parent_asin"])
        faltam = int(lista["score_rr"].isna().sum())
        if faltam:
            print(f"  {mid}: {faltam} pares sem nota, fica de fora")
            continue
        lista["pos_rr"] = reordenar(lista, "score_rr")
        # fusão RRF da posição da 1ª etapa com a do reranker; peso escolhido pelo NDCG@10 na metade A
        melhor = None
        for w in PESOS_FUSAO:
            lista["s_fus"] = w / (RRF_C + lista["pos_rr"]) + (1 - w) / (RRF_C + lista["posicao"])
            p = pos_alvo(lista.assign(pos_f=reordenar(lista, "s_fus")), cons, "pos_f")
            nd = por_consulta(p)["ndcg@10"][A].mean()
            if melhor is None or nd > melhor[0]:
                melhor = (nd, w, p)
        variantes = {"sem": pos_alvo(lista, cons, "posicao"), "rr": pos_alvo(lista, cons, "pos_rr"), "fusao": melhor[2]}
        for v, pos in variantes.items():
            m = por_consulta(pos)
            pq[(mid, v)] = m
            lin = {"id": mid, "metodo": nome, "reranker": v, "peso_fusao": melhor[1] if v == "fusao" else None}
            for k, x in m.items():
                lin[k] = x.mean()
                lin[f"{k}_novo"], lin[f"{k}_conhecido"] = x[novo].mean(), x[~novo].mean()
                lin[f"{k}_proj_teste"] = FRAC_NOVO_TESTE * lin[f"{k}_novo"] + (1 - FRAC_NOVO_TESTE) * lin[f"{k}_conhecido"]
            linhas.append(lin)
    ref = pq[(REFERENCIA, "sem")]
    for lin in linhas:
        m = pq[(lin["id"], lin["reranker"])]
        for met in ("ndcg@10", "mrr@10", "recall@10"):
            for alvo, base in (("sem_rr", pq[(lin["id"], "sem")]), ("F2", ref)):
                d, inf, sup = bootstrap(m[met] - base[met])
                lin[f"dif_{alvo}_{met}"], lin[f"dif_{alvo}_{met}_inf"], lin[f"dif_{alvo}_{met}_sup"] = d, inf, sup
    df = pd.DataFrame(linhas)
    df.to_csv(DIR / f"fatorial_{variante}.csv", index=False)
    print(f"\nvariante {variante}, {len(cons)} consultas de validação (NDCG@10 e diferença pareada contra o mesmo método sem reranker)")
    print(f"{'id':6} {'método':44} {'R@100':>6} {'sem':>6} {'rr':>6} {'fusão':>6} {'w':>4}  {'rr - sem [IC95]':>24}  {'novo sem→rr':>13} {'conh sem→rr':>13}")
    for mid in df["id"].unique():
        g = df[df["id"] == mid].set_index("reranker")
        s, r, f = g.loc["sem"], g.loc["rr"], g.loc["fusao"]
        print(f"{mid:6} {s['metodo'][:44]:44} {s['recall@100']:6.3f} {s['ndcg@10']:6.3f} {r['ndcg@10']:6.3f} {f['ndcg@10']:6.3f} {f['peso_fusao']:4.1f}  "
              f"{r['dif_sem_rr_ndcg@10']:+.3f} [{r['dif_sem_rr_ndcg@10_inf']:+.3f}; {r['dif_sem_rr_ndcg@10_sup']:+.3f}]  "
              f"{s['ndcg@10_novo']:.3f}→{r['ndcg@10_novo']:.3f} {s['ndcg@10_conhecido']:.3f}→{r['ndcg@10_conhecido']:.3f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ca = sub.add_parser("candidatos")
    ca.add_argument("--incremental", action="store_true", help="mantém os blocos já pontuados e acrescenta os pares novos")
    av = sub.add_parser("avaliar")
    av.add_argument("--variante", required=True, help="meta, reviews, ft_meta... (prefixo rr_<variante>_c*)")
    a = ap.parse_args(argv)
    candidatos(a.incremental) if a.cmd == "candidatos" else avaliar(a.variante)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
