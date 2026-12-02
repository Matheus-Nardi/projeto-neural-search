"""Gera os vetores BGE-M3 do catálogo e das consultas (I01).

Uso:
    python -m src.neural.vetorizar --alvo catalogo
    python -m src.neural.vetorizar --alvo val test val_sem_cola
    python -m src.neural.vetorizar --tokens   # só mede o tamanho dos textos

Saída (contrato em docs/tarefas.md):
    artefatos/vetores/bgem3_{alvo}.npy        matriz float32 (n x 1024), norma 1
    artefatos/vetores/bgem3_{alvo}_ids.parquet coluna única ``id``, mesma ordem
    artefatos/vetores/bgem3_info.json          modelo, limite de tokens, tempo, hardware
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.contratos import validar_parquet, validar_vetores
from src.neural import modelo as m

# alvo -> (arquivo de entrada relativo a artefatos/, esquema, coluna de ID)
ALVOS: dict[str, tuple[str, str, str]] = {
    "catalogo": ("catalogo.parquet", "catalogo", "parent_asin"),
    "val": ("consultas_val.parquet", "consultas", "query_id"),
    "test": ("consultas_test.parquet", "consultas", "query_id"),
    "val_sem_cola": ("sem_cola/consultas_val_sem_cola.parquet", "consultas", "query_id"),
}


def carregar_textos(alvo: str, artefatos: Path) -> tuple[list[str], list[str]]:
    """Devolve (ids, textos) do alvo. O catálogo fica ordenado por ``parent_asin``."""
    arquivo, esquema, col_id = ALVOS[alvo]
    df = validar_parquet(artefatos / arquivo, esquema, permitir_extras=True)
    if alvo == "catalogo":
        df = df.sort_values("parent_asin", kind="mergesort").reset_index(drop=True)
    return df[col_id].astype(str).tolist(), df["texto"].astype(str).tolist()


def _atualizar_info(caminho: Path, alvo: str, dados: dict) -> None:
    info = json.loads(caminho.read_text()) if caminho.exists() else {}
    info.setdefault("alvos", {})[alvo] = dados
    info["modelo"] = m.MODELO_HF
    info["revisao"] = m.revisao_modelo()
    info["dimensao"] = m.DIMENSAO
    info["precisao_inferencia"] = "fp16"
    info["dtype_gravado"] = "float32"
    info["normalizado"] = True
    info["ambiente"] = m.ambiente()
    caminho.write_text(json.dumps(info, indent=2, ensure_ascii=False))


def medir_tokens(modelo, artefatos: Path) -> None:
    """Imprime a distribuição de tokens de cada alvo (para escolher o limite)."""
    for alvo in ALVOS:
        _, textos = carregar_textos(alvo, artefatos)
        n = m.contar_tokens(modelo, textos)
        pct = np.percentile(n, [50, 90, 95, 99, 100]).astype(int)
        acima = {lim: round(float((n > lim).mean()) * 100, 2) for lim in (512, 1024, 2048)}
        print(
            f"[{alvo}] n={len(n)} p50={pct[0]} p90={pct[1]} p95={pct[2]} "
            f"p99={pct[3]} max={pct[4]} | % acima de {acima}"
        )


def vetorizar_alvo(modelo, alvo: str, artefatos: Path, lote: int) -> None:
    ids, textos = carregar_textos(alvo, artefatos)
    n_tokens = m.contar_tokens(modelo, textos)
    truncados = int((n_tokens > modelo.max_seq_length).sum())

    inicio = time.perf_counter()
    vetores = m.vetorizar(modelo, textos, lote=lote)
    tempo = time.perf_counter() - inicio

    pasta = artefatos / "vetores"
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_npy = pasta / f"{m.NOME_MODELO}_{alvo}.npy"
    caminho_ids = pasta / f"{m.NOME_MODELO}_{alvo}_ids.parquet"
    np.save(caminho_npy, vetores)
    pd.DataFrame({"id": ids}).to_parquet(caminho_ids, index=False)
    validar_vetores(caminho_npy, caminho_ids)

    dados = {
        "entrada": ALVOS[alvo][0],
        "n": len(ids),
        "max_tokens": modelo.max_seq_length,
        "n_truncados": truncados,
        "pct_truncados": round(truncados / len(ids) * 100, 3),
        "tokens_p50": int(np.median(n_tokens)),
        "lote": lote,
        "tempo_s": round(tempo, 1),
        "ms_por_texto": round(tempo / len(ids) * 1000, 3),
    }
    _atualizar_info(pasta / f"{m.NOME_MODELO}_info.json", alvo, dados)
    print(f"[{alvo}] {vetores.shape} em {tempo:.1f}s; truncados={truncados} -> {caminho_npy}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alvo", nargs="+", choices=list(ALVOS), default=list(ALVOS))
    p.add_argument("--max-tokens", type=int, default=m.MAX_TOKENS_PADRAO)
    p.add_argument("--lote", type=int, default=m.LOTE_PADRAO)
    p.add_argument("--tokens", action="store_true", help="só mede os tokens")
    p.add_argument("--artefatos", type=Path, default=None)
    args = p.parse_args(argv)

    artefatos = args.artefatos or config.obter_artefatos()
    modelo = m.carregar_modelo(args.max_tokens)
    if args.tokens:
        medir_tokens(modelo, artefatos)
        return 0
    for alvo in args.alvo:
        vetorizar_alvo(modelo, alvo, artefatos, args.lote)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
