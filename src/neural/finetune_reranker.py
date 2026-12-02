"""Fine-tuning do reranker (cross-encoder bge-reranker-v2-m3) com reviews do TREINO.

Receita do FlagEmbedding para rerankers: cada consulta vira um grupo de ``grupo`` textos
(1 jogo certo + ``grupo - 1`` negativos difíceis minerados pela 1ª etapa), e a perda é a
entropia cruzada da nota do jogo certo contra as do grupo (perda *listwise*). Os
negativos vêm do bi-encoder ajustado (``negativos.py``, filtro TopK-PercPos), porque o
reranker precisa aprender a separar exatamente o que a 1ª etapa confunde.

Memória: igual ao bi-encoder (568 M parâmetros), AdamW com estado na CPU, fp16 misto e
gradient checkpointing. Os grupos são inteiros dentro de cada mini-lote, então acumular
gradiente entre mini-lotes dá exatamente o gradiente do passo inteiro.

Validação durante o treino: reordena o top-100 da 1ª etapa numa amostra fixa da
validação e guarda o checkpoint de maior NDCG@10.

Uso:
    python -m src.neural.finetune_reranker --pares artefatos/treino/pares_lim10f_neg7_A.parquet \
        --candidatos-val resultados/bge_ft_A_val.parquet --saida artefatos/treino/reranker/ft1
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.neural.otimizador_cpu import AdamWNaCPU, EscalaPerda
from src.neural.reranker import (FP16, Pareador, amostrar_consultas, metricas, pontuar, posicao_alvo,
                                 reordenar, tensores)


def mini_lotes_de_grupos(tam_grupo: np.ndarray, orcamento: int) -> list[np.ndarray]:
    """Agrupa consultas (grupos inteiros) com n_textos * maior_texto <= orçamento."""
    ordem = np.argsort(-tam_grupo[:, 1], kind="stable")       # col 1 = maior texto do grupo
    lotes, atual, maior = [], [], 0
    for i in ordem:
        m = max(maior, int(tam_grupo[i, 1]))
        if atual and (len(atual) + 1) * tam_grupo[i, 0] * m > orcamento:
            lotes.append(np.array(atual)); atual, m = [], int(tam_grupo[i, 1])
        atual.append(i); maior = m
    if atual:
        lotes.append(np.array(atual))
    return lotes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pares", type=Path, required=True, help="parquet com texto, parent_asin, neg_1..neg_k")
    ap.add_argument("--candidatos-val", required=True, help="top-100 da 1ª etapa na validação (relativo a artefatos/)")
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--modelo", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--grupo", type=int, default=8, help="1 positivo + (grupo-1) negativos")
    ap.add_argument("--consultas-por-passo", type=int, default=32)
    ap.add_argument("--n-consultas", type=int, default=0, help="limita os pares de treino (0 = todos)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--aquecimento", type=float, default=0.1)
    ap.add_argument("--epocas", type=int, default=1)
    ap.add_argument("--max-q", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--orc-tokens", type=int, default=16384, help="tokens com padding por mini-lote de treino")
    ap.add_argument("--amostra-val", type=int, default=1000)
    ap.add_argument("--avaliar-a-cada", type=int, default=0)
    ap.add_argument("--max-passos", type=int, default=0)
    ap.add_argument("--semente", type=int, default=42)
    a = ap.parse_args(argv)

    a.saida.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.semente)
    rng = np.random.default_rng(a.semente)
    art = config.ARTEFATOS

    pares = pd.read_parquet(a.pares)
    cols_neg = sorted((c for c in pares.columns if c.startswith("neg_")), key=lambda c: int(c[4:]))[: a.grupo - 1]
    if len(cols_neg) < a.grupo - 1:
        raise SystemExit(f"{a.pares} tem {len(cols_neg)} negativos; o grupo pede {a.grupo - 1}.")
    if a.n_consultas and a.n_consultas < len(pares):
        pares = pares.iloc[np.sort(rng.choice(len(pares), a.n_consultas, replace=False))].reset_index(drop=True)
    pares = pares.reset_index(drop=True)
    pares["qid"] = [f"tr_{i}" for i in range(len(pares))]

    cat = pd.read_parquet(art / "catalogo.parquet", columns=["parent_asin", "texto"])
    docs = dict(zip(cat["parent_asin"].astype(str), cat["texto"].fillna("").astype(str)))

    # validação fixa
    cons_val = amostrar_consultas(pd.read_parquet(art / "consultas_val.parquet"), a.amostra_val)
    cand_val = pd.read_parquet(art / a.candidatos_val)
    cand_val = cand_val[cand_val["query_id"].isin(set(cons_val["query_id"]))].sort_values(
        ["query_id", "posicao"]).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(a.modelo)
    modelo = AutoModelForSequenceClassification.from_pretrained(a.modelo, torch_dtype=torch.float32).cuda()
    modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    textos_q = dict(zip(pares["qid"], pares["texto"].astype(str))) | dict(zip(cons_val["query_id"], cons_val["texto"].astype(str)))
    par = Pareador(tok, textos_q, docs, a.max_q, a.max_tokens)
    pares_val = list(zip(cand_val["query_id"], cand_val["parent_asin"]))

    # ids de cada grupo e tamanhos (n_textos, maior texto)
    colunas = ["parent_asin"] + cols_neg
    grupos_ids = [[par.par(q, row[c]) for c in colunas] for q, row in zip(pares["qid"], pares[colunas].to_dict("records"))]
    tam = np.array([[len(g), max(len(x) for x in g)] for g in grupos_ids])

    ordem = rng.permutation(len(pares))
    passos_ep = len(ordem) // a.consultas_por_passo
    total = passos_ep * a.epocas if not a.max_passos else a.max_passos
    otim = AdamWNaCPU(modelo.named_parameters(), lr=a.lr, weight_decay=a.weight_decay)
    aquec = max(1, int(a.aquecimento * total))
    agenda = torch.optim.lr_scheduler.LambdaLR(
        otim.opt, lambda s: min((s + 1) / aquec, max(0.0, (total - s) / max(1, total - aquec))))
    escala = EscalaPerda()
    info = {"args": {k: str(v) for k, v in vars(a).items()}, "n_pares": len(pares), "passos_total": total,
            "tokens_por_grupo_mediana": int(np.median(tam[:, 0] * tam[:, 1]))}
    print(json.dumps(info, ensure_ascii=False), flush=True)
    log = open(a.saida / "log.jsonl", "a")
    melhor, passo = -1.0, 0

    def avaliar(rotulo):
        nonlocal melhor
        otim.zero_grad(); torch.cuda.empty_cache()
        t = time.time()
        s = pontuar(modelo, par, pares_val)
        modelo.train()
        r = metricas(posicao_alvo(reordenar(cand_val, s), cons_val))
        r.update({"rotulo": rotulo, "passo": passo, "t_avaliacao_s": round(time.time() - t, 1)})
        print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
        if r["ndcg@10"] > melhor:
            melhor = r["ndcg@10"]
            modelo.save_pretrained(a.saida / "melhor"); tok.save_pretrained(a.saida / "melhor")
            json.dump(r, open(a.saida / "melhor.json", "w"), indent=2)

    r0 = metricas(posicao_alvo(cand_val, cons_val)); r0.update({"rotulo": "1a_etapa", "passo": 0})
    log.write(json.dumps(r0) + "\n"); print(json.dumps(r0), flush=True)
    avaliar("antes_do_treino")
    modelo.train()

    for ep in range(a.epocas):
        perm = ordem if ep == 0 else rng.permutation(len(pares))
        for b in range(passos_ep):
            if a.max_passos and passo >= a.max_passos:
                break
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            lote = perm[b * a.consultas_por_passo:(b + 1) * a.consultas_por_passo]
            perda_total = 0.0
            for mini in mini_lotes_de_grupos(tam[lote], a.orc_tokens):
                ids = [x for i in lote[mini] for x in grupos_ids[i]]
                with torch.autocast(**FP16):
                    logit = modelo(**tensores(ids, tok.pad_token_id)).logits.float().view(len(mini), a.grupo)
                perda = F.cross_entropy(logit, torch.zeros(len(mini), dtype=torch.long, device="cuda"),
                                        reduction="sum") / len(lote)
                (perda * escala.escala).backward()
                perda_total += float(perda.item())
            torch.cuda.synchronize(); t1 = time.time()
            ok = escala.desescalar(otim.gpu)
            if ok:
                ok = math.isfinite(float(torch.nn.utils.clip_grad_norm_(otim.gpu, 1.0)))
            if ok:
                otim.step(); agenda.step()
            escala.atualizar(ok)
            otim.zero_grad()
            passo += 1
            reg = {"passo": passo, "epoca": ep, "perda": round(perda_total, 4), "passo_ok": ok,
                   "lr": agenda.get_last_lr()[0], "escala_perda": escala.escala,
                   "t_fwd_bwd_s": round(t1 - t0, 2), "t_otimizador_s": round(time.time() - t1, 2),
                   "vram_pico_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "ram_pico_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
            print(json.dumps(reg), flush=True); log.write(json.dumps(reg) + "\n"); log.flush()
            if a.avaliar_a_cada and passo % a.avaliar_a_cada == 0:
                avaliar(f"passo_{passo}")
        if not a.max_passos:
            avaliar(f"fim_epoca_{ep}")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
