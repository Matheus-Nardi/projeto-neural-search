"""Rota ``/experimentos``: o que o ajuste fino, as variações, os híbridos e o reranker acrescentam (validação).

Lê só arquivos já gerados, sem recalcular nada:
- ``variacoes/rodadas.csv`` (I03: todas as rodadas, com segmentos e IC pareado contra a F2);
- ``variacoes/pesos_ep{e}.npy``, ``variacoes/matrizes/{vocab.json,uni_meta.npz}`` (BM25 ajustado);
- ``treino/reranker/fatorial/fatorial_{meta,reviews,ft_meta}.csv`` (reranker em todas as 1ª etapas, amostra de 2.000).
Cada seção some sozinha se o arquivo dela ainda não existir.
"""

from __future__ import annotations

import json
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from src import config
from src.web.dependencias import contexto_base, obter_estado, templates

logger = logging.getLogger(__name__)
router = APIRouter()

TRAJETORIA: tuple[tuple[str, str, str], ...] = (
    ("N0", "Neural original", "BGE-M3 sem ajuste"),
    ("FT-A", "Versão 1", "144 mil pares review → jogo, 1 época"),
    ("FT-T1", "Versão 2", "escala da perda 20 → 50"),
    ("FT-T2", "Versão 3", "+ 3 jogos parecidos, mas errados, por par"),
    ("FT-T4", "Versão 4", "taxa de aprendizado 1e-5 → 2e-5"),
    ("FT-T6", "Versão 5", "2 épocas"),
    ("FT-F", "Versão 6", "até 50 reviews por jogo (302 mil pares)"),
    ("FT-F2", "Neural ajustado (versão 7)", "+1 época, com novos jogos parecidos"),
)
SEM_GANHO: tuple[tuple[str, str], ...] = (("FT-T3", "só pares sem ruído"), ("FT-T5", "lote 256 → 1.024"))

# (id, rótulo, tipo): tipo "principal", "reviews" (adendo), "popularidade" (adendo) ou "" (variação)
GRUPOS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("Baselines", (("P0", "Popularidade (total no treino)", "principal"), ("T0", "TF-IDF", "principal"),
                   ("B1", "BM25", "principal"))),
    ("BM25: variações", (("B6", "BM25, com reviews", "reviews"), ("B4", "BM25 com pesos aprendidos", ""),
                         ("B17", "BM25 com pesos aprendidos, com reviews", "reviews"),
                         ("B11", "BM25 com todas as reviews do treino", "reviews"),
                         ("B16", "BM25 com todas as reviews, pesos aprendidos e popularidade", "popularidade"))),
    ("Neural (BGE-M3)", (("N0", "Neural original", "principal"), ("N1", "Neural original, com reviews", "reviews"),
                ("FT-F2", "Neural ajustado", "principal"), ("N5", "Neural ajustado, com reviews", "reviews"),
                ("N10", "Neural ajustado + treino extra com reviews", ""), ("N9", "Neural ajustado + treino extra, com reviews", "reviews"),
                ("N8", "Neural ajustado, média dos vetores sem e com reviews", ""), ("N6", "Neural ajustado + popularidade", "popularidade"))),
    ("Híbridos (RRF)", (("H3", "Híbrido simples: neural ajustado + BM25", ""), ("H7", "Híbrido de 3 listas: neural ajustado sem e com reviews + BM25 com todas as reviews", "reviews"),
                        ("H8", "Híbrido com popularidade: neural ajustado + BM25 com todas as reviews", "popularidade"))),
)
# cada linha comparada com a base de onde saiu (a pergunta "essa mudança ajudou?"), e não com o melhor método
BASE: dict[str, str] = {"B6": "B1", "B4": "B1", "B17": "B1", "B11": "B1", "B16": "B1", "N0": "B1", "N1": "N0",
                        "FT-F2": "N0", "N5": "FT-F2", "N10": "FT-F2", "N9": "FT-F2", "N8": "FT-F2", "N6": "FT-F2",
                        "H3": "FT-F2", "H7": "FT-F2", "H8": "FT-F2", "T0": "B1"}
NOME_BASE: dict[str, str] = {"B1": "BM25", "N0": "Neural original", "FT-F2": "Neural ajustado"}
EMPATE = 0.005                       # diferenças de Recall@100 menores que isso aparecem como empate

LEXICOS: tuple[tuple[str, str], ...] = (("B1", "BM25"), ("B6", "BM25 com reviews"), ("B4", "BM25 com pesos aprendidos"),
                                        ("B17", "BM25 com pesos e reviews"))
NEURAIS: tuple[tuple[str, str], ...] = (("N0", "Original"), ("N1", "Original, com reviews"), ("FT-F2", "Ajustado"),
                                        ("N5", "Ajustado, com reviews"), ("N10", "Ajustado + treino extra"),
                                        ("N9", "Ajustado + treino extra, com reviews"))
RERANKER_IDS: tuple[str, ...] = ("N0", "N1", "B1", "B6", "B4", "B17", "FT-F2", "N5", "N10", "N9", "H3", "H7", "H8")


def fmt(v: Any, casas: int = 3, sinal: bool = False) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(x):
        return "—"
    s = f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"
    return s.replace(".", ",").replace("-", "−")


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@lru_cache(maxsize=4)
def _rodadas(caminho: str, _m: float) -> pd.DataFrame | None:
    p = Path(caminho)
    return pd.read_csv(p).set_index("id") if p.exists() else None


def linha(d: pd.DataFrame, rid: str, rotulo: str, tipo: str) -> dict[str, Any] | None:
    if rid not in d.index:
        return None
    r = d.loc[rid]
    base = BASE.get(rid)
    comp = {"base": "", "dif": "—", "veredito": "", "classe": "neutro"}
    if base in d.index:
        dif = float(r["recall@100"] - d.loc[base, "recall@100"])
        veredito, classe = (("empate", "neutro") if abs(dif) < EMPATE else
                            ("melhorou", "pos") if dif > 0 else ("piorou", "neg"))
        comp = {"base": NOME_BASE.get(base, base), "dif": fmt(dif, sinal=True), "veredito": veredito, "classe": classe}
    return {
        "id": rid, "rotulo": rotulo, "tipo": tipo,
        "r100": fmt(r["recall@100"]), "ndcg": fmt(r["ndcg@10"]),
        "novo": fmt(r["recall@100_novo"]), "conhecido": fmt(r["recall@100_conhecido"]),
        "proj": fmt(r["recall@100_proj_teste"]), **comp,
    }


def grafico_trajetoria(d: pd.DataFrame) -> dict[str, Any] | None:
    linhas = [(rid, nome, muda) for rid, nome, muda in TRAJETORIA if rid in d.index]
    if len(linhas) < 2:
        return None
    x0, larg, alt_linha, topo = 250, 430, 46, 20
    escala = lambda v: larg * v / 0.7  # noqa: E731 - eixo de 0 a 0,7
    barras = []
    for i, (rid, nome, muda) in enumerate(linhas):
        r100, ndcg = float(d.loc[rid, "recall@100"]), float(d.loc[rid, "ndcg@10"])
        y = topo + i * alt_linha
        barras.append({"nome": nome, "muda": muda, "y": y, "w": escala(r100), "wn": escala(ndcg),
                       "r100": fmt(r100), "ndcg": fmt(ndcg), "final": rid == "FT-F2", "base": rid == "N0"})
    bm25 = float(d.loc["B1", "recall@100"]) if "B1" in d.index else None
    altura = topo + len(linhas) * alt_linha + 26
    return {"barras": barras, "x0": x0, "largura": x0 + larg + 90, "altura": altura,
            "bm25_x": x0 + escala(bm25) if bm25 else None, "bm25": fmt(bm25) if bm25 else "",
            "ticks": [{"x": x0 + escala(t), "rotulo": fmt(t, 1)} for t in (0, .1, .2, .3, .4, .5, .6, .7)],
            "y_eixo": altura - 18,
            "sem_ganho": [f"{muda}: {fmt(d.loc[rid, 'recall@100'])}"
                          for rid, muda in SEM_GANHO if rid in d.index]}


def grade_hibridos(d: pd.DataFrame) -> dict[str, Any] | None:
    ids = [f"HX-{lx}-{nx}" for nx, _ in NEURAIS for lx, _ in LEXICOS]
    if not any(i in d.index for i in ids):
        return None
    vals = [float(d.loc[i, "recall@100"]) for i in ids if i in d.index]
    lo, hi = min(vals), max(vals)
    def celula(rid: str) -> dict[str, Any]:
        if rid not in d.index:
            return {"vazio": True}
        v = float(d.loc[rid, "recall@100"])
        return {"r100": fmt(v), "ndcg": fmt(d.loc[rid, "ndcg@10"]), "novo": fmt(d.loc[rid, "recall@100_novo"]),
                "pct": round(12 + 70 * (v - lo) / max(hi - lo, 1e-9)), "escolhido": ""}
    linhas = []
    for nx, nn in NEURAIS:
        so = celula(nx) if nx in d.index else {"vazio": True}
        linhas.append({"rotulo": nn, "celulas": [celula(f"HX-{lx}-{nx}") for lx, _ in LEXICOS], "sozinho": so})
    return {"colunas": [ln for _, ln in LEXICOS], "linhas": linhas}


@lru_cache(maxsize=2)
def _pesos_bm25(pasta: str, _m: float) -> dict[str, Any] | None:
    var = Path(pasta)
    try:
        epoca = json.loads((var / "topos" / "B4.json").read_text())["escolhido"]["epoca"]
        razao = np.load(var / f"pesos_ep{epoca}.npy")
        vocab = json.loads((var / "matrizes" / "vocab.json").read_text())
        import scipy.sparse as sp

        df = np.asarray((sp.load_npz(var / "matrizes" / "uni_meta.npz") > 0).sum(0)).ravel()
    except Exception as exc:  # noqa: BLE001 - seção opcional
        logger.info("Pesos do BM25 ajustado indisponíveis: %s", exc)
        return None
    palavras = np.empty(len(vocab), dtype=object)
    for p, i in vocab.items():
        palavras[i] = p
    ok = np.where((df >= 100) & (razao != 1.0))[0]          # palavras em 100+ jogos, que o treino mexeu
    ordem = ok[np.argsort(razao[ok])]
    item = lambda i: {"palavra": palavras[i], "fator": f"×{fmt(razao[i], 2)}", "jogos": int(df[i])}  # noqa: E731
    return {"sobem": [item(i) for i in ordem[::-1][:14]], "caem": [item(i) for i in ordem[:14]], "epoca": epoca}


@lru_cache(maxsize=8)
def _fatorial(caminho: str, _m: float) -> pd.DataFrame | None:
    p = Path(caminho)
    return pd.read_csv(p) if p.exists() else None


def tabela_reranker(art: Path, d: pd.DataFrame | None) -> dict[str, Any] | None:
    pasta = art / "treino" / "reranker" / "fatorial"
    fs = {v: _fatorial(str(pasta / f"fatorial_{v}.csv"), _mtime(pasta / f"fatorial_{v}.csv"))
          for v in ("meta", "reviews", "ft_meta")}
    if fs["meta"] is None:
        return None
    rot = {rid: r for _, itens in GRUPOS for rid, r, _ in itens} | {
        f"HX-{lx}-{nx}": f"{nn} + {ln}" for nx, nn in NEURAIS for lx, ln in LEXICOS}
    def valor(v: str, rid: str, rr: str) -> tuple[str, str]:
        f = fs[v]
        if f is None:
            return "em treino" if v == "ft_meta" else "—", ""
        g = f[(f["id"] == rid) & (f["reranker"] == rr)]
        if g.empty:
            return "—", ""
        r = g.iloc[0]
        if rr == "sem":
            return fmt(r["ndcg@10"]), ""
        classe = "pos" if r["dif_sem_rr_ndcg@10_inf"] > 0 else "neg" if r["dif_sem_rr_ndcg@10_sup"] < 0 else "neutro"
        return fmt(r["ndcg@10"]), classe
    linhas = []
    for rid in RERANKER_IDS:
        sem, _ = valor("meta", rid, "sem")
        if sem == "—":
            continue
        cel = {v: valor(v, rid, "rr") for v in ("meta", "reviews", "ft_meta")}
        cel["fusao"] = valor("ft_meta", rid, "fusao") if fs["ft_meta"] is not None else ("—", "")
        linhas.append({"rotulo": rot.get(rid, rid), "sem": sem, "cel": cel,
                       "r100": fmt(fs["meta"][(fs["meta"]["id"] == rid) & (fs["meta"]["reranker"] == "sem")]["recall@100"].iloc[0])})
    return {"linhas": linhas, "ft_pronto": fs["ft_meta"] is not None}


def tabela_teste(art: Path) -> dict[str, Any] | None:
    arq = art / "teste" / "resumo_teste.csv"
    if not arq.exists():
        return None
    d = pd.read_csv(arq)
    principais = {"B1", "N0", "FT-F2"}
    nomes = {rid: r for _, itens in GRUPOS for rid, r, _ in itens}   # o CSV guarda os nomes internos (F2...)
    topo = float(d["recall@100"].max())
    bm25 = float(d.loc[d["id"] == "B1", "recall@100"].iloc[0]) if (d["id"] == "B1").any() else None
    linhas = []
    for _, r in d.iterrows():
        cor = "#199e70" if r["id"] == "FT-F2" else "#7cc7a8" if r["id"] in ("N5", "H7", "H8") else \
              "#aab7c4" if r["id"] in ("N0", "N1") else "#e8a17a" if r["id"] != "P0" else "#d9c27a"
        linhas.append({"rotulo": nomes.get(r["id"], r["metodo"]), "principal": r["id"] in principais, "r100": fmt(r["recall@100"]),
                       "ndcg": fmt(r["ndcg@10"]), "novo": fmt(r["recall@100_novo"]),
                       "conhecido": fmt(r["recall@100_conhecido"]), "pct": round(100 * r["recall@100"] / topo, 1),
                       "cor": cor})
    rodado = json.loads((art / "teste" / "RODADO.json").read_text()) if (art / "teste" / "RODADO.json").exists() else {}
    return {"linhas": linhas, "n": rodado.get("n_consultas"), "quando": str(rodado.get("quando", ""))[:10],
            "bm25_pct": round(100 * bm25 / topo, 1) if bm25 else None, "bm25": fmt(bm25)}


def tabela_ann(art: Path) -> dict[str, Any] | None:
    arq = art / "ann" / "ann_completo.csv"
    if not arq.exists():
        return None
    d = pd.read_csv(arq)
    escolhas = [("Flat (exata)", None, "Busca exata (compara com todos os jogos)"),
                ("HNSW", 64, "HNSW (grafo), efSearch 64"), ("HNSW", 128, "HNSW (grafo), efSearch 128"),
                ("HNSW", 512, "HNSW (grafo), efSearch 512"), ("IVF (", 16, "IVF (256 grupos), nprobe 16"),
                ("IVF (", 64, "IVF (256 grupos), nprobe 64"), ("IVF-PQ", 64, "IVF-PQ (vetor comprimido em 64 bytes), nprobe 64"),
                ("Qdrant HNSW", 128, "Qdrant HNSW (o da demo), ef 128")]
    exata = d[d["indice"].str.startswith("Flat") & (d["k"] == 100)].iloc[0]
    linhas = []
    for prefixo, v, rotulo in escolhas:
        g = d[d["indice"].str.startswith(prefixo) & (d["k"] == 100)]
        g = g[g["valor_parametro"].isna()] if v is None else g[g["valor_parametro"] == v]
        if g.empty:
            continue
        r = g.iloc[0]
        g10 = d[(d["indice"] == r["indice"]) & (d["k"] == 10) & ((d["valor_parametro"] == v) if v is not None else d["valor_parametro"].isna())]
        linhas.append({"rotulo": rotulo, "ann10": fmt(g10["ann_recall"].iloc[0]) if not g10.empty else "—",
                       "ann100": fmt(r["ann_recall"]), "p50": fmt(r["latencia_p50_ms"], 2),
                       "vezes": f"{exata['latencia_p50_ms'] / r['latencia_p50_ms']:.0f}×".replace(".", ","),
                       "rel": fmt(r["recall100_relevancia"]), "tam": "—" if pd.isna(r["tamanho_mb"]) else f"{r['tamanho_mb']:.0f} MB",
                       "destaque": prefixo == "HNSW" and v == 128, "exata": v is None})
    return {"linhas": linhas}


def carregar(art: Path) -> dict[str, Any]:
    arq = art / "variacoes" / "rodadas.csv"
    d = _rodadas(str(arq), _mtime(arq))
    if d is None:
        return {"disponivel": False}
    grupos = []
    for titulo, itens in GRUPOS:
        ls = [x for rid, r, t in itens if (x := linha(d, rid, r, t)) is not None]
        if ls:
            grupos.append({"titulo": titulo, "linhas": ls})
    pesos = _pesos_bm25(str(art / "variacoes"), _mtime(art / "variacoes" / "pesos_ep1.npy"))
    ganho = None
    if all(i in d.index for i in ("B1", "B4", "N0", "FT-F2")):
        ganho = {"bm25": fmt(d.loc["B4", "recall@100"] - d.loc["B1", "recall@100"], sinal=True),
                 "neural": fmt(d.loc["FT-F2", "recall@100"] - d.loc["N0", "recall@100"], sinal=True)}
    return {"disponivel": True, "n_rodadas": len(d), "grupos": grupos, "trajetoria": grafico_trajetoria(d),
            "grade": grade_hibridos(d), "pesos": pesos, "ganho_ajuste": ganho, "reranker": tabela_reranker(art, d),
            "teste": tabela_teste(art), "ann": tabela_ann(art)}


@router.get("/experimentos", response_class=HTMLResponse)
def pagina_experimentos(request: Request) -> HTMLResponse:
    art = obter_estado(request).dir_artefatos or config.obter_artefatos()
    try:
        dados = carregar(Path(art))
    except Exception:  # noqa: BLE001 - a página nunca derruba o site
        logger.exception("Falha ao montar /experimentos.")
        dados = {"disponivel": False}
    ctx = contexto_base(request, titulo_pagina="Experimentos")
    ctx["dados"] = dados
    return templates.TemplateResponse(request, "experimentos.html", ctx)
