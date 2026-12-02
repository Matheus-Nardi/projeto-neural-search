"""Segunda etapa: reranker cross-encoder sobre o top-K de um método de 1ª etapa.

Um *cross-encoder* lê a review e o texto do jogo JUNTOS (atenção cruzada entre as duas
partes) e devolve uma nota de relevância. É bem mais caro que o bi-encoder (uma passada
por par, não um vetor por texto), por isso só reordena os candidatos que a 1ª etapa
trouxe: não muda o Recall@100 desses candidatos, só a ORDEM dentro deles (NDCG@10, MRR).

Formato de entrada do XLM-R (bge-reranker-v2-m3): ``<s> review </s></s> jogo </s>``,
com a review cortada em ``max_q`` tokens e o par inteiro em ``max_tokens``.

Saídas (em ``artefatos/resultados/`` só para rodadas completas; amostras vão para
``artefatos/treino/reranker/``):
- ``{nome}_{split}.parquet`` no contrato ``resultados`` (ordem do reranker);
- ``{nome}_{split}_scores.parquet``: query_id, parent_asin, pos_1a_etapa, score_1a_etapa,
  score_rr (permite fundir as duas notas depois, na CPU).

Uso:
    python -m src.neural.reranker --candidatos resultados/bge_ft_A_val.parquet --split val \
        --modelo BAAI/bge-reranker-v2-m3 --nome rr_zs --amostra 500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.contratos import validar_dataframe

FP16 = dict(device_type="cuda", dtype=torch.float16)


# ---------------------------------------------------------------- montagem dos pares
class Pareador:
    """Tokeniza consultas e jogos UMA vez (arrays int32) e monta os ids de cada par sob demanda."""

    def __init__(self, tok, consultas: dict[str, str], docs: dict[str, str], max_q: int, max_tokens: int):
        self.tok, self.max_q, self.max_tokens = tok, max_q, max_tokens
        self.q = self._ids(consultas, max_q)
        self.d = self._ids(docs, max_tokens)
        self._ini = np.array([tok.cls_token_id], dtype=np.int32)
        self._meio = np.array([tok.sep_token_id, tok.sep_token_id], dtype=np.int32)
        self._fim = np.array([tok.sep_token_id], dtype=np.int32)

    def _ids(self, textos: dict[str, str], limite: int) -> dict[str, np.ndarray]:
        chaves = list(textos)
        ids = self.tok([textos[k] for k in chaves], add_special_tokens=False, truncation=True,
                       max_length=limite)["input_ids"]
        return {k: np.asarray(v, dtype=np.int32) for k, v in zip(chaves, ids)}

    def _montar(self, q: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.concatenate([self._ini, q, self._meio, d, self._fim])

    def par(self, qid: str, asin: str) -> np.ndarray:
        q = self.q[qid]
        espaco = self.max_tokens - len(q) - 4          # <s> q </s></s> d </s>
        return self._montar(q, self.d[asin][:max(espaco, 1)])


def lotes_por_orcamento(tamanhos: np.ndarray, orcamento: int) -> list[np.ndarray]:
    """Índices ordenados do maior para o menor, em lotes com n * maior <= orçamento."""
    ordem = np.argsort(-tamanhos, kind="stable")
    lotes, i = [], 0
    while i < len(ordem):
        n = max(1, orcamento // int(tamanhos[ordem[i]]))
        lotes.append(ordem[i:i + n])
        i += n
    return lotes


def tensores(ids: list[np.ndarray], pad: int) -> dict[str, torch.Tensor]:
    m = max(len(x) for x in ids)
    inp = np.full((len(ids), m), pad, dtype=np.int64)
    att = np.zeros((len(ids), m), dtype=np.int64)
    for i, x in enumerate(ids):
        inp[i, :len(x)] = x
        att[i, :len(x)] = 1
    inp, att = torch.from_numpy(inp).pin_memory(), torch.from_numpy(att).pin_memory()
    return {"input_ids": inp.cuda(non_blocking=True), "attention_mask": att.cuda(non_blocking=True)}


@torch.no_grad()
def pontuar(modelo, pareador: Pareador, pares: list[tuple[str, str]], orcamento: int = 65536,
            progresso: bool = False) -> np.ndarray:
    modelo.eval()
    ids = [pareador.par(q, a) for q, a in pares]
    tam = np.array([len(x) for x in ids])
    out = np.empty(len(ids), dtype=np.float32)
    lotes = lotes_por_orcamento(tam, orcamento)
    t0 = time.time()
    for j, lote in enumerate(lotes):
        with torch.autocast(**FP16):
            logit = modelo(**tensores([ids[i] for i in lote], pareador.tok.pad_token_id)).logits
        out[lote] = logit.float().view(-1).cpu().numpy()
        if progresso and j % 200 == 0:
            print(f"  lote {j}/{len(lotes)} {time.time() - t0:.0f}s", flush=True)
    return out


# ---------------------------------------------------------------- métricas
def posicao_alvo(res: pd.DataFrame, gabarito: pd.DataFrame) -> np.ndarray:
    m = gabarito[["query_id", "parent_asin"]].merge(res[["query_id", "parent_asin", "posicao"]],
                                                     how="left", on=["query_id", "parent_asin"])
    return m["posicao"].fillna(np.inf).to_numpy(dtype=float)


def metricas(pos: np.ndarray) -> dict[str, float]:
    return {"recall@10": float((pos <= 10).mean()), "recall@100": float((pos <= 100).mean()),
            "ndcg@10": float(np.where(pos <= 10, 1 / np.log2(pos + 1), 0.0).mean()),
            "mrr@10": float(np.where(pos <= 10, 1 / pos, 0.0).mean())}


def reordenar(cand: pd.DataFrame, score_rr: np.ndarray) -> pd.DataFrame:
    """Ordena cada consulta pelo score do reranker (empate: posição da 1ª etapa)."""
    df = cand[["query_id", "parent_asin", "posicao"]].rename(columns={"posicao": "pos_1a_etapa"}).copy()
    df["score"] = score_rr.astype(np.float64)
    df = df.sort_values(["query_id", "score", "pos_1a_etapa"], ascending=[True, False, True], kind="mergesort")
    df["posicao"] = df.groupby("query_id", sort=False).cumcount() + 1
    return df[["query_id", "parent_asin", "posicao", "score"]].reset_index(drop=True)


def amostrar_consultas(consultas: pd.DataFrame, n: int, semente: int = 42) -> pd.DataFrame:
    if not n or n >= len(consultas):
        return consultas
    idx = np.sort(np.random.default_rng(semente).choice(len(consultas), n, replace=False))
    return consultas.iloc[idx].reset_index(drop=True)


def carregar_modelo(nome: str):
    tok = AutoTokenizer.from_pretrained(nome)
    modelo = AutoModelForSequenceClassification.from_pretrained(nome, torch_dtype=torch.float16).cuda()
    return tok, modelo


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidatos", required=True, help="resultados da 1ª etapa (relativo a artefatos/)")
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--modelo", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--nome", required=True)
    ap.add_argument("--catalogo", default="catalogo.parquet", help="texto do jogo (relativo a artefatos/)")
    ap.add_argument("--amostra", type=int, default=0, help="nº de consultas (0 = todas)")
    ap.add_argument("--profundidade", type=int, default=100)
    ap.add_argument("--max-q", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--orcamento", type=int, default=65536, help="tokens com padding por lote")
    a = ap.parse_args(argv)

    art = config.ARTEFATOS
    cons = pd.read_parquet(art / f"consultas_{a.split}.parquet")
    cons = amostrar_consultas(cons, a.amostra)
    cand = pd.read_parquet(art / a.candidatos)
    cand = cand[cand["query_id"].isin(set(cons["query_id"])) & (cand["posicao"] <= a.profundidade)]
    cand = cand.sort_values(["query_id", "posicao"]).reset_index(drop=True)
    cat = pd.read_parquet(art / a.catalogo, columns=["parent_asin", "texto"])
    docs = dict(zip(cat["parent_asin"].astype(str), cat["texto"].fillna("").astype(str)))
    docs = {k: docs[k] for k in set(cand["parent_asin"])}

    tok, modelo = carregar_modelo(a.modelo)
    par = Pareador(tok, dict(zip(cons["query_id"], cons["texto"].astype(str))), docs, a.max_q, a.max_tokens)
    t = time.time()
    s = pontuar(modelo, par, list(zip(cand["query_id"], cand["parent_asin"])), a.orcamento, progresso=True)
    dt = time.time() - t
    res = reordenar(cand, s)
    validar_dataframe(res, "resultados")

    antes, depois = metricas(posicao_alvo(cand, cons)), metricas(posicao_alvo(res, cons))
    destino = (art / "resultados") if not a.amostra else (art / "treino" / "reranker")
    destino.mkdir(parents=True, exist_ok=True)
    sufixo = f"_amostra{a.amostra}" if a.amostra else ""
    res.to_parquet(destino / f"{a.nome}_{a.split}{sufixo}.parquet", index=False)
    cand.rename(columns={"posicao": "pos_1a_etapa", "score": "score_1a_etapa"}).assign(score_rr=s).to_parquet(
        destino / f"{a.nome}_{a.split}{sufixo}_scores.parquet", index=False)
    resumo = {"nome": a.nome, "modelo": a.modelo, "candidatos": a.candidatos, "split": a.split,
              "n_consultas": len(cons), "n_pares": len(cand), "max_q": a.max_q, "max_tokens": a.max_tokens,
              "tempo_s": round(dt, 1), "pares_por_s": round(len(cand) / dt, 1),
              "antes": antes, "depois": depois}
    (destino / f"{a.nome}_{a.split}{sufixo}.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(json.dumps(resumo, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
