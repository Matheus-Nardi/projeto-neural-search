"""Benchmark busca exata × ANN (T05, pergunta 2 da avaliação, seção 4 do relatório).

Uso:
    python -m src.ann.benchmark --modelo bge_ft2            # vetores artefatos/vetores/bge_ft2_*
    python -m src.ann.benchmark --modelo bge_ft2 --sem-qdrant

O que mede (só validação; o teste não é lido):
- **Referência**: FAISS ``IndexFlatIP`` = busca exata (produto interno = cosseno, vetores de norma 1).
- **HNSW** (grafo em camadas; varia ``efSearch``), **IVF** (k-means em ``nlist`` grupos; varia ``nprobe``) e
  **IVF-PQ** (IVF + vetores comprimidos em códigos de ``m`` bytes; varia ``nprobe``), todos no FAISS.
- **Qdrant HNSW** (o índice da demo; varia ``hnsw_ef``), numa coleção temporária com a mesma configuração.
- **ANN Recall@K**: fração do top K da busca exata que o índice aproximado também devolve (mede a aproximação,
  não a relevância). Também o **Recall@100 e o NDCG@10 de relevância** (jogo certo da review), para ver quanto
  da perda chega ao usuário.
- **Latência por consulta** (p50/p95, uma *thread*, uma consulta por vez, só a busca no índice; o vetor da
  consulta já está pronto), **tempo de construção** e **tamanho do índice** serializado.

Saídas em ``artefatos/ann/``: ``ann.parquet`` (contrato ``ann``), ``ann_completo.csv`` (com as métricas de
relevância), ``info.json`` (máquina, versões, amostra) e o gráfico ``docs/figuras/ann_recall_latencia.png``.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import config
from src.contratos import validar_dataframe

KS = (10, 100)
EF_SEARCH = (16, 32, 64, 128, 256, 512)
NPROBE = (1, 2, 4, 8, 16, 32, 64)


# ---------------------------------------------------------------- dados
def carregar(modelo: str, n: int, semente: int = 42, art: Path | None = None) -> dict[str, Any]:
    art = art or config.ARTEFATOS
    v = art / "vetores"
    d = np.ascontiguousarray(np.load(v / f"{modelo}_catalogo.npy"), dtype=np.float32)
    asins = pd.read_parquet(v / f"{modelo}_catalogo_ids.parquet")["id"].astype(str).to_numpy()
    q = np.load(v / f"{modelo}_val.npy").astype(np.float32)
    qids = pd.read_parquet(v / f"{modelo}_val_ids.parquet")["id"].astype(str).to_numpy()
    cons = pd.read_parquet(art / "consultas_val.parquet", columns=["query_id", "parent_asin"])
    alvo_por_q = dict(zip(cons["query_id"].astype(str), cons["parent_asin"].astype(str)))
    idx = np.sort(np.random.default_rng(semente).choice(len(q), min(n, len(q)), replace=False))
    ix = {a: i for i, a in enumerate(asins)}
    alvo = np.array([ix.get(alvo_por_q.get(qids[i], ""), -1) for i in idx])
    return {"d": d, "q": np.ascontiguousarray(q[idx]), "alvo": alvo, "asins": asins, "n_total_consultas": len(q)}


# ---------------------------------------------------------------- medidas
def ann_recall(aprox: np.ndarray, exato: np.ndarray, k: int) -> float:
    """Média, por consulta, de |top-k aproximado ∩ top-k exato| / k."""
    acertos = [len(set(a[:k][a[:k] >= 0]) & set(e[:k])) for a, e in zip(aprox, exato)]
    return float(np.mean(acertos) / k)


def relevancia(top: np.ndarray, alvo: np.ndarray) -> dict[str, float]:
    """Recall@100 e NDCG@10 do jogo certo (um relevante por consulta)."""
    h = top == alvo[:, None]
    pos = np.where(h.any(1), h.argmax(1) + 1, 0)
    return {"recall100_relevancia": float((pos > 0).mean()),
            "ndcg10_relevancia": float(np.where((pos > 0) & (pos <= 10), 1 / np.log2(np.maximum(pos, 1) + 1), 0).mean())}


def cronometrar(buscar_um: Callable[[np.ndarray], np.ndarray], q: np.ndarray, k: int, aquecimento: int = 50
                ) -> tuple[np.ndarray, float, float]:
    """Busca consulta a consulta; devolve (top k, p50 ms, p95 ms)."""
    for i in range(min(aquecimento, len(q))):
        buscar_um(q[i:i + 1])
    tops, tempos = [], []
    for i in range(len(q)):
        t0 = time.perf_counter()
        r = buscar_um(q[i:i + 1])
        tempos.append((time.perf_counter() - t0) * 1000)
        tops.append(r)
    t = np.array(tempos)
    return np.vstack(tops), float(np.percentile(t, 50)), float(np.percentile(t, 95))


def tamanho_mb(indice) -> float:
    import faiss

    return float(faiss.serialize_index(indice).nbytes / 1e6)


# ---------------------------------------------------------------- índices FAISS
def indices_faiss(d: np.ndarray, nlist: int, m_pq: int, m_hnsw: int, ef_construcao: int):
    """Gera (nome, parametro, valores, indice, construcao_s, ajustar(valor))."""
    import faiss

    dim = d.shape[1]
    vivos = []                                       # mantém os quantizadores vivos enquanto os índices existirem
    construir = lambda: faiss.omp_set_num_threads(16)  # noqa: E731 - construção com várias threads (registrado na nota)
    construir()
    t0 = time.perf_counter()
    flat = faiss.IndexFlatIP(dim)
    flat.add(d)
    yield "Flat (exata)", None, [None], flat, time.perf_counter() - t0, lambda _v: None

    construir()
    t0 = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(dim, m_hnsw, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = ef_construcao
    hnsw.add(d)
    def ef(v, h=hnsw):
        h.hnsw.efSearch = int(v)
    yield f"HNSW (M={m_hnsw})", "efSearch", list(EF_SEARCH), hnsw, time.perf_counter() - t0, ef

    for nome, criar in ((f"IVF (nlist={nlist})", lambda qz: faiss.IndexIVFFlat(qz, dim, nlist, faiss.METRIC_INNER_PRODUCT)),
                        (f"IVF-PQ (nlist={nlist}, m={m_pq})",
                         lambda qz: faiss.IndexIVFPQ(qz, dim, nlist, m_pq, 8, faiss.METRIC_INNER_PRODUCT))):
        construir()
        t0 = time.perf_counter()
        qz = faiss.IndexFlatIP(dim)
        ivf = criar(qz)
        ivf.train(d)
        ivf.add(d)
        vivos.append(qz)
        def npb(v, i=ivf):
            i.nprobe = int(v)
        yield nome, "nprobe", list(NPROBE), ivf, time.perf_counter() - t0, npb


# ---------------------------------------------------------------- Qdrant (o índice da demo)
def medir_qdrant(dados: dict, exato: np.ndarray, kmax: int, m: int = 16, ef_construcao: int = 100) -> list[dict]:
    from qdrant_client import QdrantClient, models

    cli = QdrantClient(url="http://localhost:6333", timeout=300)
    nome = "ann_benchmark_tmp"
    if cli.collection_exists(nome):
        cli.delete_collection(nome)
    d = dados["d"]
    t0 = time.perf_counter()
    cli.create_collection(nome, vectors_config=models.VectorParams(size=d.shape[1], distance=models.Distance.DOT),
                          hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef_construcao))
    cli.upload_collection(nome, vectors=d, ids=range(len(d)), batch_size=512, wait=True)
    while cli.get_collection(nome).status != models.CollectionStatus.GREEN:
        time.sleep(0.5)
    construcao = time.perf_counter() - t0
    linhas = []
    try:
        for exata, valores in ((True, [None]), (False, list(EF_SEARCH))):
            for v in valores:
                params = models.SearchParams(exact=True) if exata else models.SearchParams(hnsw_ef=int(v))
                def um(x, p=params):
                    pts = cli.query_points(nome, query=x[0].tolist(), limit=kmax, search_params=p).points
                    r = np.full(kmax, -1, np.int64)
                    r[:len(pts)] = [p_.id for p_ in pts]
                    return r[None]
                top, p50, p95 = cronometrar(um, dados["q"], kmax, aquecimento=20)
                for k in KS:
                    linhas.append({"indice": f"Qdrant {'exata' if exata else f'HNSW (m={m})'}",
                                   "parametro": None if exata else "hnsw_ef", "valor_parametro": v, "k": k,
                                   "ann_recall": ann_recall(top, exato, k), "latencia_p50_ms": p50,
                                   "latencia_p95_ms": p95, "construcao_s": construcao, "tamanho_mb": np.nan,
                                   **relevancia(top, dados["alvo"])})
                print(f"  Qdrant {'exata' if exata else v}: ANN Recall@10 {linhas[-2]['ann_recall']:.4f}  p50 {p50:.2f} ms", flush=True)
    finally:
        cli.delete_collection(nome)
    return linhas


# ---------------------------------------------------------------- execução
def rodar(modelo: str, n: int, *, nlist: int = 256, m_pq: int = 64, m_hnsw: int = 16, ef_construcao: int = 100,
          com_qdrant: bool = True, art: Path | None = None) -> pd.DataFrame:
    import faiss

    dados = carregar(modelo, n, art=art)
    kmax = max(KS)
    linhas: list[dict] = []
    exato = None
    for nome, parametro, valores, indice, construcao, ajustar in indices_faiss(dados["d"], nlist, m_pq, m_hnsw, ef_construcao):
        tam = tamanho_mb(indice)
        faiss.omp_set_num_threads(1)                 # latência de uma consulta numa thread
        for v in valores:
            ajustar(v)
            top, p50, p95 = cronometrar(lambda x: indice.search(x, kmax)[1], dados["q"], kmax)
            if exato is None:
                exato = top                          # o Flat é a referência
            for k in KS:
                linhas.append({"indice": nome, "parametro": parametro, "valor_parametro": v, "k": k,
                               "ann_recall": ann_recall(top, exato, k), "latencia_p50_ms": p50, "latencia_p95_ms": p95,
                               "construcao_s": construcao, "tamanho_mb": tam, **relevancia(top, dados["alvo"])})
            print(f"  {nome} {parametro or ''} {v if v is not None else ''}: ANN Recall@10 {linhas[-2]['ann_recall']:.4f} "
                  f"@100 {linhas[-1]['ann_recall']:.4f}  p50 {p50:.2f} ms  ({construcao:.1f} s, {tam:.0f} MB)", flush=True)
    if com_qdrant:
        try:
            linhas += medir_qdrant(dados, exato, kmax)
        except Exception as exc:  # noqa: BLE001 - sem Qdrant, o benchmark FAISS continua valendo
            print(f"  Qdrant indisponível: {exc!r}", flush=True)
    df = pd.DataFrame(linhas)
    df.insert(0, "modelo", modelo)
    df["valor_parametro"] = df["valor_parametro"].astype(float)
    df.attrs.update(n_consultas=len(dados["q"]), n_total_consultas=dados["n_total_consultas"], n_itens=len(dados["d"]))
    return df


def grafico(df: pd.DataFrame, destino: Path, k: int = 10) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = df[df["k"] == k]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    cores = {"HNSW": "#199e70", "IVF-PQ": "#b87a00", "IVF": "#3987e5", "Qdrant HNSW": "#9085e9"}
    for nome, s in g.groupby("indice", sort=False):
        if nome.startswith(("Flat", "Qdrant exata")):
            ax.axvline(s["latencia_p50_ms"].iloc[0], color="#565959" if nome.startswith("Flat") else "#b9b2f0",
                       ls="--", lw=1.2, label=f"{nome}: {s['latencia_p50_ms'].iloc[0]:.1f} ms")
            continue
        cor = next((c for p, c in cores.items() if nome.startswith(p)), "#565959")
        s = s.sort_values("latencia_p50_ms")
        ax.plot(s["latencia_p50_ms"], s["ann_recall"], "o-", color=cor, label=nome, lw=1.8, ms=4.5)
        for _, r in s.iterrows():
            ax.annotate(f"{int(r['valor_parametro'])}", (r["latencia_p50_ms"], r["ann_recall"]), fontsize=7,
                        xytext=(3, -9), textcoords="offset points", color=cor)
    ax.set_xscale("log")
    ax.set_xlabel("Latência por consulta, p50 (ms, escala log, 1 thread)")
    ax.set_ylabel(f"ANN Recall@{k} (contra a busca exata)")
    ax.set_title(f"Busca exata × aproximada: {df['modelo'].iloc[0]}, {df.attrs.get('n_itens', '')} jogos")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    import faiss

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="bge_ft2", help="prefixo dos vetores em artefatos/vetores")
    ap.add_argument("--n-consultas", type=int, default=2000, help="amostra fixa da validação (semente 42)")
    ap.add_argument("--nlist", type=int, default=256)
    ap.add_argument("--m-pq", type=int, default=64, help="bytes por vetor no PQ (1.024 dimensões / m por subespaço)")
    ap.add_argument("--m-hnsw", type=int, default=16, help="vizinhos por nó (16 = padrão do Qdrant)")
    ap.add_argument("--ef-construcao", type=int, default=100)
    ap.add_argument("--sem-qdrant", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    df = rodar(a.modelo, a.n_consultas, nlist=a.nlist, m_pq=a.m_pq, m_hnsw=a.m_hnsw, ef_construcao=a.ef_construcao,
               com_qdrant=not a.sem_qdrant)
    saida = config.ARTEFATOS / "ann"
    saida.mkdir(parents=True, exist_ok=True)
    contrato = df[df["tamanho_mb"].notna()].drop(columns=["recall100_relevancia", "ndcg10_relevancia"])
    validar_dataframe(contrato.reset_index(drop=True), "ann")
    contrato.to_parquet(saida / "ann.parquet", index=False)
    df.to_csv(saida / "ann_completo.csv", index=False)
    grafico(df, Path(__file__).resolve().parents[2] / "docs" / "figuras" / "ann_recall_latencia.png")
    info = {"modelo": a.modelo, "n_consultas": df.attrs["n_consultas"], "n_total_consultas_val": df.attrs["n_total_consultas"],
            "n_itens": df.attrs["n_itens"], "args": vars(a), "faiss": faiss.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "cpu": _cpu(), "threads_busca": 1, "threads_construcao_faiss": 16, "tempo_total_s": round(time.time() - t0, 1),
            "observacao": "latência só da busca no índice (vetor da consulta pronto); máquina com outros processos rodando"}
    (saida / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(info, ensure_ascii=False))
    return 0


def _cpu() -> str:
    try:
        for linha in Path("/proc/cpuinfo").read_text().splitlines():
            if linha.startswith("model name"):
                return linha.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


if __name__ == "__main__":
    raise SystemExit(main())
