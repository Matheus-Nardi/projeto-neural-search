"""Exporta um modelo (base ou ajustado) no formato do contrato: vetores + top 100.

Segue as convenções do I01 (``src/neural/vetorizar.py`` e ``gerar_resultados.py``):
- vetores em ``artefatos/vetores/{nome}_{alvo}.npy`` (float32, renormalizados em float32)
  e ``{nome}_{alvo}_ids.parquet`` (coluna única ``id``, mesma ordem);
- catálogo ordenado por ``parent_asin``;
- top 100 por busca EXATA (produto interno = cosseno) em ``resultados/{nome}_{split}.parquet``.

O TESTE só é tocado com ``--incluir-teste``: ele deve ser rodado uma única vez,
com o modelo já escolhido na validação.

Uso:
    python -m src.neural.exportar --modelo artefatos/treino/rodada_A/melhor --nome bgem3ft_a
    python -m src.neural.exportar --modelo ... --nome ... --incluir-teste
    # forma B (reviews como conteúdo): outro catálogo, mesmo modelo
    python -m src.neural.exportar --modelo ... --nome bgem3ft_a_rev \
        --catalogo com_reviews_uteis/catalogo.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src import config
from src.contratos import validar_dataframe, validar_vetores

K = config.TOP_K_PADRAO


def vetorizar(modelo, textos: list[str], lote: int) -> np.ndarray:
    v = modelo.encode(textos, batch_size=lote, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)  # a normalização em fp16 deixa normas como 1,0002
    return np.ascontiguousarray(v)


def top_k_exato(q: np.ndarray, d: np.ndarray, k: int = K) -> tuple[np.ndarray, np.ndarray]:
    dt = torch.from_numpy(d).cuda()
    idx, sc = [], []
    for i in range(0, len(q), 1024):
        s = torch.from_numpy(q[i:i + 1024]).cuda() @ dt.T
        r = torch.topk(s, k, dim=1)
        idx.append(r.indices.cpu().numpy()); sc.append(r.values.cpu().numpy())
    return np.concatenate(idx), np.concatenate(sc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, help="pasta do modelo salvo ou nome no Hugging Face")
    ap.add_argument("--nome", required=True, help="prefixo dos arquivos (ex.: bgem3ft_a)")
    ap.add_argument("--catalogo", default="catalogo.parquet", help="relativo a artefatos/")
    ap.add_argument("--incluir-teste", action="store_true")
    ap.add_argument("--so-teste", action="store_true",
                    help="reaproveita o catálogo já exportado com este --nome e vetoriza SÓ as consultas de teste "
                         "(não reescreve catálogo nem validação)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--lote", type=int, default=32)
    a = ap.parse_args(argv)

    art = config.ARTEFATOS
    pasta_vet = art / "vetores"; pasta_vet.mkdir(parents=True, exist_ok=True)
    pasta_res = art / "resultados"; pasta_res.mkdir(parents=True, exist_ok=True)
    modelo = SentenceTransformer(a.modelo, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    modelo.max_seq_length = a.max_tokens
    info = {"modelo": a.modelo, "catalogo": a.catalogo, "max_tokens": a.max_tokens,
            "precisao_inferencia": "fp16", "dtype_gravado": "float32", "normalizado": True, "alvos": {}}

    def salvar(alvo, ids, vet, t):
        npy, ids_pq = pasta_vet / f"{a.nome}_{alvo}.npy", pasta_vet / f"{a.nome}_{alvo}_ids.parquet"
        np.save(npy, vet)
        pd.DataFrame({"id": ids}).to_parquet(ids_pq, index=False)
        validar_vetores(npy, ids_pq)
        info["alvos"][alvo] = {"n": len(ids), "tempo_s": round(t, 1)}
        print(f"[{alvo}] {vet.shape} em {t:.0f}s -> {npy}")

    cat = pd.read_parquet(art / a.catalogo).sort_values("parent_asin", kind="mergesort").reset_index(drop=True)
    asins = cat["parent_asin"].astype(str).to_numpy()
    if a.so_teste:
        info_antiga = json.loads((pasta_vet / f"{a.nome}_info.json").read_text())
        if info_antiga["catalogo"] != a.catalogo or Path(info_antiga["modelo"]).resolve() != Path(a.modelo).resolve():
            raise SystemExit(f"{a.nome}: o catálogo exportado veio de {info_antiga['modelo']} / {info_antiga['catalogo']}")
        ids_cat = pd.read_parquet(pasta_vet / f"{a.nome}_catalogo_ids.parquet")["id"].astype(str).to_numpy()
        if not np.array_equal(ids_cat, asins):
            raise SystemExit(f"{a.nome}: ids do catálogo exportado não batem com {a.catalogo}")
        d = np.load(pasta_vet / f"{a.nome}_catalogo.npy")
        info = info_antiga
    else:
        t = time.perf_counter(); d = vetorizar(modelo, cat["texto"].astype(str).tolist(), a.lote)
        salvar("catalogo", asins.tolist(), d, time.perf_counter() - t)

    splits = ["test"] if a.so_teste else ["val"] + (["test"] if a.incluir_teste else [])
    for split in splits:
        cons = pd.read_parquet(art / f"consultas_{split}.parquet")
        t = time.perf_counter(); q = vetorizar(modelo, cons["texto"].astype(str).tolist(), a.lote)
        salvar(split, cons["query_id"].astype(str).tolist(), q, time.perf_counter() - t)
        idx, sc = top_k_exato(q, d)
        df = pd.DataFrame({
            "query_id": np.repeat(cons["query_id"].astype(str).to_numpy(), K),
            "parent_asin": asins[idx.ravel()],
            "posicao": np.tile(np.arange(1, K + 1, dtype=np.int64), len(cons)),
            "score": sc.ravel().astype(np.float64),
        })
        validar_dataframe(df, "resultados")
        destino = pasta_res / f"{a.nome}_{split}.parquet"
        df.to_parquet(destino, index=False)
        print(f"[{split}] top {K} de {len(cons)} consultas -> {destino}")

    (pasta_vet / f"{a.nome}_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
