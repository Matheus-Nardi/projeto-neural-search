"""Minera negativos difíceis para o fine-tuning.

Negativo difícil = um jogo que o modelo acha parecido com a review, mas que NÃO é o
jogo avaliado. Os negativos do próprio lote são quase sempre fáceis (jogos aleatórios);
os difíceis ensinam a separar jogos parecidos (ex.: dois jogos de corrida).

Minerar com o modelo JÁ AJUSTADO (e não com o base) dá negativos mais difíceis: os do
modelo base já ficaram fáceis para o ajustado (ideia do ANCE, Xiong et al., 2021).

Risco: falso negativo, ou seja, um "negativo" que na verdade também serviria à review
(o catálogo tem versões/plataformas do mesmo jogo, sequências, coletâneas). Filtros:
- título limpo (sem plataforma) igual ao do jogo certo -> descartado;
- nota maior que ``frac_pos`` (95%) da nota do jogo certo -> descartado, porque o modelo
  não consegue separá-los e é provável que também sirva (filtro "TopK-PercPos" do
  NV-Retriever, Moreira et al., 2024);
- sorteio entre os ``fim`` primeiros candidatos que sobram, varrendo até ``janela``
  posições (TopK-PercPos: o filtro vem antes do corte em K). Se sobrarem menos que
  ``n_neg``, completa com jogos aleatórios.

Correção de 27/11: a 1ª versão cortava em ``fim`` posições ANTES de filtrar. Como o jogo
certo de uma review muitas vezes não está no topo, 51% dos pares do lim10 ficavam com
negativos aleatórios. Ver ``docs/notas/I02.md``.

Uso:
    python -m src.neural.negativos --pares artefatos/treino/pares_lim50.parquet \
        --modelo artefatos/treino/rodada_A/melhor --n-neg 3 --sufixo A
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src import config
from src.dados.texto import limpar_titulo


def selecionar(top_i: np.ndarray, top_s: np.ndarray, alvo: np.ndarray, s_pos: np.ndarray,
               tid: np.ndarray, n_neg: int, fim: int, frac_pos: float,
               rng: np.random.Generator) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """TopK-PercPos vetorizado: dos candidatos em ordem de nota, descarta o próprio jogo, os de
    mesmo título e os acima de ``frac_pos`` x nota do positivo; dos ``fim`` primeiros que
    sobram, sorteia ``n_neg``. Linhas com menos de ``n_neg`` válidos completam com aleatórios.

    Devolve (índices escolhidos [n, n_neg], contagens, profundidade em que o ``fim``-ésimo
    válido apareceu, ou a janela inteira se não apareceu, e nº de válidos usados, até ``fim``).
    """
    n, w = top_i.shape
    proprio = top_i == alvo[:, None]
    mesmo_titulo = ~proprio & (tid[alvo][:, None] >= 0) & (tid[top_i] == tid[alvo][:, None])
    nota_alta = ~proprio & ~mesmo_titulo & (top_s > frac_pos * s_pos[:, None])
    valido = ~(proprio | mesmo_titulo | nota_alta)
    ordem_valido = np.cumsum(valido, axis=1)
    usado = valido & (ordem_valido <= fim)
    # só conta descartes até o ponto em que o fim-ésimo válido foi achado
    alcance = (ordem_valido - valido) < fim
    cont = {"titulo": int((mesmo_titulo & alcance).sum()), "nota": int((nota_alta & alcance).sum())}
    tem_fim = ordem_valido[:, -1] >= fim
    prof = np.where(tem_fim, np.argmax(ordem_valido >= fim, axis=1) + 1, w)
    # sorteio sem reposição entre os usados: chave aleatória, inválidos vão para o fim
    chave = np.where(usado, rng.random((n, w)), np.inf)
    sel = np.argsort(chave, axis=1)[:, :n_neg]
    esc = np.take_along_axis(top_i, sel, axis=1)
    ok = np.take_along_axis(usado, sel, axis=1)
    faltam = ~ok.all(axis=1)
    cont["completados"] = int(faltam.sum())
    for r in np.flatnonzero(faltam):
        tomados = set(esc[r][ok[r]].tolist()) | {int(alvo[r])}
        extra = [c for c in rng.permutation(len(tid))[: n_neg * 8].tolist() if c not in tomados]
        esc[r][~ok[r]] = extra[: int((~ok[r]).sum())]
    return esc, cont, prof, usado.sum(axis=1)


CHAVE_PAR = ["user_id", "parent_asin", "texto"]


def minerar(pares: pd.DataFrame, modelo_nome: str, n_neg: int, fim: int, frac_pos: float,
            semente: int, max_tokens: int = 2048, janela: int = 1000,
            salvar_vetores: Path | None = None, de_vetores: Path | None = None,
            dispositivo: str = "cuda") -> tuple[pd.DataFrame, dict]:
    catalogo = pd.read_parquet(config.ARTEFATOS / "catalogo.parquet")
    catalogo = catalogo[catalogo["texto"].fillna("").str.strip() != ""].reset_index(drop=True)
    ids = catalogo["parent_asin"].astype(str).to_numpy()
    pos_idx = {a: i for i, a in enumerate(ids)}
    titulo = np.array([limpar_titulo(t) for t in catalogo["titulo"].fillna("")], dtype=object)

    if de_vetores is not None:
        # reaproveita vetores gravados (de um conjunto de pares que CONTÉM estes)
        assert (pd.read_parquet(de_vetores / "catalogo_ids.parquet")["id"].to_numpy() == ids).all()
        # o mesmo (usuário, jogo, texto) pode repetir; texto igual => vetor igual, fica a 1ª linha
        chaves = pd.read_parquet(de_vetores / "pares_chaves.parquet").reset_index(names="_linha")
        chaves = chaves.drop_duplicates(CHAVE_PAR, keep="first")
        linha = pares[CHAVE_PAR].merge(chaves, on=CHAVE_PAR, how="left")["_linha"]
        assert len(linha) == len(pares)
        if linha.isna().any():
            raise ValueError(f"{int(linha.isna().sum())} pares sem vetor em {de_vetores}")
        d = torch.from_numpy(np.load(de_vetores / "catalogo.npy"))
        q = torch.from_numpy(np.load(de_vetores / "pares.npy", mmap_mode="r")[linha.to_numpy(dtype=np.int64)])
        modelo_nome = json.loads((de_vetores / "info.json").read_text())["modelo"]
    else:
        modelo = SentenceTransformer(modelo_nome, device="cuda", model_kwargs={"torch_dtype": torch.float16})
        modelo.max_seq_length = max_tokens
        enc = dict(batch_size=32, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True)
        d = modelo.encode(catalogo["texto"].tolist(), **enc).half()
        q = modelo.encode(pares["texto"].tolist(), **enc).half()
        del modelo
        torch.cuda.empty_cache()
        if salvar_vetores is not None:
            salvar_vetores.mkdir(parents=True, exist_ok=True)
            np.save(salvar_vetores / "catalogo.npy", d.cpu().numpy())
            np.save(salvar_vetores / "pares.npy", q.cpu().numpy())
            pd.DataFrame({"id": ids}).to_parquet(salvar_vetores / "catalogo_ids.parquet", index=False)
            pares[CHAVE_PAR].to_parquet(salvar_vetores / "pares_chaves.parquet", index=False)
            (salvar_vetores / "info.json").write_text(json.dumps(
                {"modelo": modelo_nome, "max_tokens": max_tokens, "dtype": "float16", "n_pares": len(pares)}))
    # CPU não tem matmul rápido em fp16: usa fp32 lá
    dt = torch.float16 if dispositivo == "cuda" else torch.float32
    d, q = d.to(dispositivo, dt), q.to(dispositivo, dt)

    rng = np.random.default_rng(semente)
    alvo = np.array([pos_idx[a] for a in pares["parent_asin"].astype(str)])
    # título limpo -> inteiro (vazio = -1, nunca igual a nada)
    cod_titulo = pd.Series(titulo).astype(str)
    tid = pd.factorize(cod_titulo)[0].astype(np.int64)
    tid[cod_titulo.to_numpy() == ""] = -1
    janela = min(janela, len(ids) - 1)
    negs = np.empty((len(pares), n_neg), dtype=object)
    cont = dict(titulo=0, nota=0, completados=0)
    rank_pos, prof_fim, n_val = [], [], []
    for i0 in range(0, len(pares), 2048):
        qb = q[i0:i0 + 2048]
        ab = alvo[i0:i0 + 2048]
        s = qb @ d.T
        s_pos = s[torch.arange(len(qb), device=s.device), torch.as_tensor(ab, device=s.device)]
        rank_pos.append((s > s_pos[:, None]).sum(1).cpu().numpy() + 1)
        top_s, top_i = torch.topk(s, janela + 1, dim=1)
        top_s, top_i = top_s.float().cpu().numpy(), top_i.cpu().numpy()
        esc, c, prof, nv = selecionar(top_i, top_s, ab, s_pos.float().cpu().numpy(), tid,
                                      n_neg, fim, frac_pos, rng)
        n_val.append(nv)
        for k in cont:
            cont[k] += c[k]
        prof_fim.append(prof)
        negs[i0:i0 + len(qb)] = ids[esc]
    rank_pos = np.concatenate(rank_pos)
    prof_fim = np.concatenate(prof_fim)
    n_val = np.concatenate(n_val)
    saida = pares.copy()
    for k in range(n_neg):
        saida[f"neg_{k + 1}"] = negs[:, k]
    # diagnóstico por par: posição do jogo certo no catálogo e quantos negativos válidos havia
    saida["pos_positivo"] = rank_pos.astype(np.int32)
    saida["n_negativos_validos"] = n_val.astype(np.int16)
    def quant(v, x): return int(np.quantile(v, x))
    resumo = {"modelo": modelo_nome, "n_pares": len(pares), "n_neg": n_neg, "fim": fim, "janela": janela,
              "frac_pos": frac_pos,
              "descartados_mesmo_titulo": cont["titulo"], "descartados_nota_alta": cont["nota"],
              "pares_completados_com_aleatorios": cont["completados"],
              "posicao_do_positivo": {"mediana": quant(rank_pos, .5), "p75": quant(rank_pos, .75), "p90": quant(rank_pos, .9),
                                      "frac_top1": float((rank_pos == 1).mean()),
                                      "frac_top50": float((rank_pos <= 50).mean())},
              "profundidade_ate_fim_validos": {"mediana": quant(prof_fim, .5), "p90": quant(prof_fim, .9),
                                               "p99": quant(prof_fim, .99)}}
    return saida, resumo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pares", type=Path, required=True)
    ap.add_argument("--modelo", default="BAAI/bge-m3")
    ap.add_argument("--n-neg", type=int, default=3)
    ap.add_argument("--fim", type=int, default=50, help="sorteia entre os N primeiros candidatos que sobram")
    ap.add_argument("--janela", type=int, default=1000,
                    help="quantas posições do ranking são varridas atrás dos N válidos")
    ap.add_argument("--frac-pos", type=float, default=0.95)
    ap.add_argument("--sufixo", default="base", help="vai no nome do arquivo (ex.: A)")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--salvar-vetores", type=Path, default=None, help="grava os vetores nesta pasta")
    ap.add_argument("--de-vetores", type=Path, default=None,
                    help="usa vetores gravados (não carrega o modelo; --modelo é ignorado)")
    ap.add_argument("--dispositivo", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--destino", type=Path, default=None, help="padrão: <pares>_neg<N>_<sufixo>.parquet")
    a = ap.parse_args(argv)
    pares = pd.read_parquet(a.pares)
    saida, resumo = minerar(pares, a.modelo, a.n_neg, a.fim, a.frac_pos, a.semente, janela=a.janela,
                            salvar_vetores=a.salvar_vetores, de_vetores=a.de_vetores,
                            dispositivo=a.dispositivo)
    destino = a.destino or a.pares.with_name(f"{a.pares.stem}_neg{a.n_neg}_{a.sufixo}.parquet")
    saida.to_parquet(destino, index=False)
    destino.with_suffix(".json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(json.dumps(resumo, ensure_ascii=False))
    print(f"-> {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
