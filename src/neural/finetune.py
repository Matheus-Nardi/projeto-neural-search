"""Fine-tuning contrastivo do BGE-M3 com pares (review do treino -> texto do jogo).

Configuração (justificativas em docs/notas/I02.md):
- modelo inteiro treinável (inclusive a tabela de vocabulário: mantém os idiomas);
- precisão mista fp16: contas em fp16, pesos mestres em fp32 (fp16 puro não aprende);
- AdamW com estado na RAM da CPU (``AdamWNaCPU``), porque o completo não cabe nos 10 GB;
- perda MNRL (InfoNCE): cada review deve ficar mais perto do seu jogo do que dos outros
  jogos do lote (e dos negativos difíceis, se houver);
- GradCache: o lote grande (ex.: 256, mais negativos) é processado em mini-lotes limitados
  por tokens, então a VRAM não depende do tamanho do lote;
- gradient checkpointing: guarda só a entrada de cada camada e recalcula o resto no backward;
- avaliação na VALIDAÇÃO durante o treino (Recall@100, NDCG@10); o teste não é tocado aqui.

GradCache em 3 passos (por lote):
  1. sem gradiente, calcula os vetores de todas as consultas e documentos (em mini-lotes);
  2. calcula a perda com o lote inteiro e o gradiente da perda em relação a cada vetor;
  3. refaz cada mini-lote com gradiente e propaga o gradiente guardado do passo 2.

Uso (benchmark curto):
    python -m src.neural.finetune --pares artefatos/treino/pares_lim10.parquet \
        --max-passos 5 --pior-caso --sem-avaliacao --saida artefatos/treino/bench
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from src import config
from src.neural.estado_treino import (aplicar_estado, ir_para_passo, ler_estado, salvar_estado,
                                      salvar_json, salvar_modelo)
from src.neural.otimizador_cpu import AdamWNaCPU, EscalaPerda

FP16 = dict(device_type="cuda", dtype=torch.float16)


# ---------------------------------------------------------------- lotes e mini-lotes
def lotes_sem_jogo_repetido(asins: np.ndarray, tamanho: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sorteia lotes em que nenhum jogo aparece duas vezes.

    Se o mesmo jogo estivesse duas vezes no lote, a perda trataria uma review dele como
    negativa da outra (falso negativo), ensinando o modelo a afastar pares corretos.
    """
    lotes, atual, vistos, adiados = [], [], set(), []
    for i in rng.permutation(len(asins)):
        candidatos, adiados = adiados + [i], []
        for j in candidatos:
            if asins[j] in vistos:
                adiados.append(j)
                continue
            atual.append(j)
            vistos.add(asins[j])
            if len(atual) == tamanho:
                lotes.append(np.array(atual))
                atual, vistos = [], set()
    return lotes  # o resto incompleto é descartado


def mini_lotes(tamanhos: np.ndarray, orcamento_tokens: int) -> list[np.ndarray]:
    """Agrupa índices ordenados por tamanho para que n_textos * maior_texto <= orçamento.

    Conta os tokens COM preenchimento (padding), que é o que ocupa a VRAM.
    """
    ordem = np.argsort(-tamanhos, kind="stable")
    grupos, atual, maior = [], [], 0
    for i in ordem:
        novo_maior = max(maior, int(tamanhos[i]))
        if atual and novo_maior * (len(atual) + 1) > orcamento_tokens:
            grupos.append(np.array(atual))
            atual, novo_maior = [], int(tamanhos[i])
        atual.append(i)
        maior = novo_maior
    if atual:
        grupos.append(np.array(atual))
    return grupos


def _vetores(modelo: SentenceTransformer, textos: list[str]) -> torch.Tensor:
    feats = modelo.tokenize(textos)
    feats = {k: v.cuda(non_blocking=True) for k, v in feats.items() if torch.is_tensor(v)}
    with torch.autocast(**FP16):
        return modelo(feats)["sentence_embedding"].float()


# ---------------------------------------------------------------- um passo de treino
def passo_gradcache(modelo, colunas: list[list[str]], tamanhos: list[np.ndarray], escala_sim: float,
                    escala_perda: float, orc_tokens: int, ids_docs: np.ndarray | None = None) -> float:
    """colunas = [consultas, documentos positivos, (negativos...)]; devolve a perda do lote.

    Os passos 1 e 3 usam os MESMOS mini-lotes e o mesmo estado aleatório, para o dropout
    ser idêntico e o gradiente ser exatamente o do lote inteiro.
    """
    # 1) vetores sem gradiente, guardando o estado do gerador aleatório (dropout) de cada mini-lote
    cache, estados, grupos_col = [], [], []
    for textos, tam in zip(colunas, tamanhos):
        grupos = mini_lotes(tam, orc_tokens)
        vet = torch.empty(len(textos), modelo.get_sentence_embedding_dimension(), device="cuda")
        est = []
        with torch.no_grad():
            for g in grupos:
                est.append(torch.cuda.get_rng_state())
                vet[torch.as_tensor(g, device="cuda")] = _vetores(modelo, [textos[i] for i in g])
        cache.append(vet)
        estados.append(est)
        grupos_col.append(grupos)

    # 2) perda do lote inteiro e gradiente em relação aos vetores
    vetores = [v.detach().requires_grad_() for v in cache]
    q, docs = vetores[0], torch.cat(vetores[1:])         # candidatos: positivos + negativos
    sim = escala_sim * q @ docs.T                          # cosseno (vetores já normalizados)
    if ids_docs is not None:
        # com negativos minerados, o negativo de uma consulta pode ser o POSITIVO de outra do lote;
        # para essa outra, a cópia do próprio jogo não pode contar como negativo (falso negativo)
        cod = torch.as_tensor(pd.factorize(ids_docs)[0], device="cuda")
        n = len(q)
        igual = cod[:n, None] == cod[None, :]
        igual[torch.arange(n, device="cuda"), torch.arange(n, device="cuda")] = False
        sim = sim.masked_fill(igual, float("-inf"))
    perda = F.cross_entropy(sim, torch.arange(len(q), device="cuda"))
    perda.backward()
    grads = [v.grad * escala_perda for v in vetores]

    # 3) refaz cada mini-lote com gradiente (mesmo dropout) e propaga o gradiente guardado
    for textos, grupos, est, g_col in zip(colunas, grupos_col, estados, grads):
        for g, estado in zip(grupos, est):
            atual = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(estado)
            v = _vetores(modelo, [textos[i] for i in g])
            torch.cuda.set_rng_state(atual)
            (v * g_col[torch.as_tensor(g, device="cuda")]).sum().backward()
    return float(perda.item())


# ---------------------------------------------------------------- avaliação na validação
@torch.no_grad()
def avaliar_validacao(modelo, catalogo: pd.DataFrame, consultas: pd.DataFrame, lote: int = 32, k: int = 100):
    modelo.eval()
    with torch.autocast(**FP16):
        d = modelo.encode(catalogo["texto"].tolist(), batch_size=lote, convert_to_tensor=True,
                          normalize_embeddings=True, show_progress_bar=False).half()
        q = modelo.encode(consultas["texto"].tolist(), batch_size=lote, convert_to_tensor=True,
                          normalize_embeddings=True, show_progress_bar=False).half()
    topo = torch.cat([torch.topk(q[i:i + 1024] @ d.T, k, dim=1).indices for i in range(0, len(q), 1024)]).cpu().numpy()
    asin_idx = {a: i for i, a in enumerate(catalogo["parent_asin"])}
    alvo = np.array([asin_idx[a] for a in consultas["parent_asin"]])
    acerto = topo == alvo[:, None]
    pos = np.where(acerto.any(1), acerto.argmax(1) + 1, 0)       # 0 = fora do top-100
    ndcg10 = np.where((pos > 0) & (pos <= 10), 1 / np.log2(pos + 1), 0.0)
    novo = consultas["item_novo"].to_numpy()
    modelo.train()
    r = {"recall@100": float((pos > 0).mean()), "ndcg@10": float(ndcg10.mean()),
         "recall@100_item_novo": float((pos[novo] > 0).mean()),
         "recall@100_item_conhecido": float((pos[~novo] > 0).mean())}
    return r, topo


# ---------------------------------------------------------------- laço principal
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pares", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--modelo", default="BAAI/bge-m3")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--lote", type=int, default=256)
    ap.add_argument("--orc-tokens", type=int, default=16384, help="tokens (com padding) por mini-lote")
    ap.add_argument("--sem-checkpointing", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--aquecimento", type=float, default=0.05, help="fração dos passos")
    ap.add_argument("--escala-sim", type=float, default=20.0, help="1/temperatura da perda")
    ap.add_argument("--epocas", type=int, default=1)
    ap.add_argument("--avaliar-a-cada", type=int, default=0, help="passos; 0 = só ao fim de cada época")
    ap.add_argument("--max-passos", type=int, default=0, help="para benchmark")
    ap.add_argument("--pior-caso", action="store_true", help="1º lote com os documentos mais longos")
    ap.add_argument("--sem-avaliacao", action="store_true")
    ap.add_argument("--max-negativos", type=int, default=99, help="usa só os N primeiros neg_*")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--catalogo", default="catalogo.parquet",
                    help="texto dos jogos (negativos e avaliação), relativo a artefatos/")
    ap.add_argument("--coluna-doc", default="",
                    help="coluna dos pares usada como documento POSITIVO (ex.: doc_rev); vazio = texto do catálogo")
    ap.add_argument("--salvar-estado-a-cada", type=int, default=14,
                    help="passos entre gravações do estado completo em saida/estado/ (0 = nunca); o mesmo "
                         "comando, rodado de novo, retoma sozinho do último estado")
    ap.add_argument("--passo-inicial", type=int, default=0,
                    help="retomada SEM estado: pula os N primeiros passos (usar com --modelo saida/melhor). "
                         "Aproximação: as médias do AdamW recomeçam do zero")
    a = ap.parse_args(argv)

    a.saida.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.semente)
    rng = np.random.default_rng(a.semente)

    pares = pd.read_parquet(a.pares)
    cols_neg = sorted((c for c in pares.columns if c.startswith("neg_")), key=lambda c: int(c[4:]))[: a.max_negativos]
    catalogo = pd.read_parquet(config.ARTEFATOS / a.catalogo)
    texto_jogo = dict(zip(catalogo["parent_asin"], catalogo["texto"]))
    consultas_val = pd.read_parquet(config.ARTEFATOS / "consultas_val.parquet")

    modelo = SentenceTransformer(a.modelo, device="cuda")
    modelo.max_seq_length = a.max_tokens
    if not a.sem_checkpointing:
        modelo[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # o pooler do XLM-R não é usado (o vetor é o token CLS da última camada): fica congelado
    for nome, p in modelo.named_parameters():
        if ".pooler." in nome:
            p.requires_grad_(False)
    modelo.train()

    # tamanhos em tokens (para montar os mini-lotes sem tokenizar duas vezes)
    tok = modelo.tokenizer
    def n_tokens(textos, bloco=2000):
        # em blocos: tokenizar 300 mil documentos longos de uma vez pediu ~83 GiB e derrubou a F_rev (30/11)
        textos = list(textos)
        n = [len(x) for i in range(0, len(textos), bloco)
             for x in tok(textos[i:i + bloco], add_special_tokens=True)["input_ids"]]
        return np.minimum(n, a.max_tokens)
    tam_q = n_tokens(pares["texto"])
    tam_doc = {k: v for k, v in zip(texto_jogo, n_tokens(texto_jogo.values()))}
    # documento positivo por par (ex.: jogo com reviews SEM a review da própria consulta)
    if a.coluna_doc:
        doc_pos = pares[a.coluna_doc].astype(str).to_numpy()
        tam_pos = n_tokens(doc_pos)
    else:
        doc_pos = np.array([texto_jogo[s] for s in pares["parent_asin"]], dtype=object)
        tam_pos = np.array([tam_doc[s] for s in pares["parent_asin"]])

    asins = pares["parent_asin"].to_numpy()
    lotes_ep = lotes_sem_jogo_repetido(asins, a.lote, rng)
    total = len(lotes_ep) * a.epocas if not a.max_passos else a.max_passos
    if a.pior_caso:  # força o caso de maior memória logo no início
        longos = sorted(set(asins), key=lambda s: -tam_doc[s])[: a.lote]
        idx_longos = pares.reset_index().drop_duplicates("parent_asin").set_index("parent_asin").loc[longos, "index"]
        lotes_ep = [idx_longos.to_numpy()] + lotes_ep

    otim = AdamWNaCPU(modelo.named_parameters(), lr=a.lr, weight_decay=a.weight_decay)
    aquec = max(1, int(a.aquecimento * total))
    agenda = torch.optim.lr_scheduler.LambdaLR(
        otim.opt, lambda s: min((s + 1) / aquec, max(0.0, (total - s) / max(1, total - aquec))))
    escala = EscalaPerda()

    info = {"args": {k: str(v) for k, v in vars(a).items()}, "n_pares": len(pares),
            "n_lotes_por_epoca": len(lotes_ep), "passos_total": total,
            "parametros_treinaveis": otim.n_parametros()}
    print(json.dumps(info, ensure_ascii=False))
    log = open(a.saida / "log.jsonl", "a")
    melhor, passo = -1.0, 0

    # retomada depois de queda de energia
    pasta_estado = a.saida / "estado"
    receita = {"pares": a.pares.name, "total": total, "lote": a.lote, "lr": a.lr, "escala_sim": a.escala_sim,
               "max_negativos": a.max_negativos, "catalogo": a.catalogo, "coluna_doc": a.coluna_doc,
               "semente": a.semente, "max_tokens": a.max_tokens}
    est = ler_estado(pasta_estado, receita) if a.salvar_estado_a_cada else None
    if est is not None:
        aplicar_estado(est, otim, agenda, escala)
        passo, melhor = est["passo"], est["melhor"]
        origem = "estado completo"
        del est
    elif a.passo_inicial:
        passo, origem = a.passo_inicial, "pesos (AdamW recomeçado)"
        ir_para_passo(agenda, passo)
        # rampa curta: as médias do AdamW recomeçam do zero e os primeiros passos são os menos confiáveis
        base = agenda.lr_lambdas[0]
        agenda.lr_lambdas = [lambda s: base(s) * min(1.0, (s - a.passo_inicial + 1) / 20)] * len(agenda.lr_lambdas)
        ir_para_passo(agenda, passo)
    inicio = passo
    if inicio:
        if (a.saida / "melhor.json").exists():
            melhor = max(melhor, json.load(open(a.saida / "melhor.json"))["recall@100"])
        reg = {"retomado_do_passo": inicio, "origem": origem, "melhor": melhor, "lr": agenda.get_last_lr()[0]}
        print(json.dumps(reg, ensure_ascii=False), flush=True)
        log.write(json.dumps(reg, ensure_ascii=False) + "\n"); log.flush()

    def avaliar(rotulo):
        nonlocal melhor
        otim.zero_grad()
        torch.cuda.empty_cache()
        t = time.time()
        r, topo = avaliar_validacao(modelo, catalogo, consultas_val)
        r.update({"rotulo": rotulo, "passo": passo, "t_avaliacao_s": round(time.time() - t, 1)})
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n"); log.flush()
        if r["recall@100"] > melhor:
            melhor = r["recall@100"]
            salvar_modelo(modelo, a.saida / "melhor")
            np.save(a.saida / "melhor_topo_val.npy", topo)
            salvar_json(r, a.saida / "melhor.json")

    def avaliar_neste_passo():
        return a.avaliar_a_cada and passo % a.avaliar_a_cada == 0 and not a.sem_avaliacao

    if not inicio and not a.sem_avaliacao:
        avaliar("antes_do_treino")
    elif inicio and avaliar_neste_passo():
        avaliar(f"passo_{passo}")     # o estado é gravado antes da avaliação do mesmo passo

    for ep in range(a.epocas):
        for i_lote, lote in enumerate(lotes_ep):
            if ep * len(lotes_ep) + i_lote < inicio:
                continue              # já treinado antes da queda
            if a.max_passos and passo >= a.max_passos:
                break
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            linhas = pares.iloc[lote]
            colunas = [linhas["texto"].tolist(), doc_pos[lote].tolist()]
            tamanhos = [tam_q[lote], tam_pos[lote]]
            for c in cols_neg:
                colunas.append([texto_jogo[s] for s in linhas[c]])
                tamanhos.append(np.array([tam_doc[s] for s in linhas[c]]))
            ids_docs = (np.concatenate([linhas["parent_asin"].to_numpy()] + [linhas[c].to_numpy() for c in cols_neg])
                        if cols_neg else None)
            perda = passo_gradcache(modelo, colunas, tamanhos, a.escala_sim, escala.escala, a.orc_tokens,
                                    ids_docs=ids_docs)
            torch.cuda.synchronize(); t1 = time.time()
            ok = escala.desescalar(otim.gpu)
            if ok:
                norma = float(torch.nn.utils.clip_grad_norm_(otim.gpu, 1.0))
                ok = math.isfinite(norma)
            if ok:
                otim.step()
                agenda.step()
            escala.atualizar(ok)
            otim.zero_grad()
            t2 = time.time()
            passo += 1
            reg = {"passo": passo, "epoca": ep, "perda": round(perda, 4), "passo_ok": ok,
                   "lr": agenda.get_last_lr()[0], "escala_perda": escala.escala,
                   "t_fwd_bwd_s": round(t1 - t0, 2), "t_otimizador_s": round(t2 - t1, 2),
                   "vram_pico_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "ram_pico_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                   "tokens_doc_max": int(tamanhos[1].max())}
            print(json.dumps(reg), flush=True)
            log.write(json.dumps(reg) + "\n"); log.flush()
            if a.salvar_estado_a_cada and passo % a.salvar_estado_a_cada == 0:
                try:
                    t3 = time.time()
                    pasta_estado.mkdir(exist_ok=True)
                    salvar_estado(pasta_estado, otim, agenda, escala, passo, melhor, receita)
                    print(json.dumps({"estado_salvo": passo, "t_s": round(time.time() - t3, 1)}), flush=True)
                except Exception as e:  # noqa: BLE001 - falha ao salvar não pode derrubar o treino
                    print(json.dumps({"aviso": f"estado não salvo: {e!r}"}), flush=True)
            if avaliar_neste_passo():
                avaliar(f"passo_{passo}")
        if not a.sem_avaliacao and not a.max_passos and inicio <= (ep + 1) * len(lotes_ep):
            avaliar(f"fim_epoca_{ep}")
    log.close()
    shutil.rmtree(pasta_estado, ignore_errors=True)   # treino completo: o estado (~7 GB por cópia) não serve mais
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
