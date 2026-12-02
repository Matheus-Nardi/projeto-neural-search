"""Pares de treino para o modelo ajustado com documentos COM reviews (2º modelo do I02).

O documento de cada jogo passa a ser o do catálogo ``com_reviews_uteis`` (metadados + até
10 reviews do treino, as mais votadas, cortadas em 500 caracteres). Problema: a review
usada como CONSULTA pode estar entre essas 10. Se ficar no documento positivo, o modelo
aprende a achar texto copiado, o que não existe na validação nem no teste (as reviews
deles são posteriores ao treino e nunca estão no catálogo).

Por isso, para cada par, ``doc_rev`` = texto do jogo no catálogo com reviews SEM a
própria review da consulta. A review é identificada por (jogo, timestamp, texto cortado
igual ao do catálogo). O jogo fica com 9 reviews nesse par; os negativos usam o texto
completo do catálogo, como na indexação.

A remontagem é conferida contra ``com_reviews_uteis/catalogo.parquet`` em 100% dos jogos.

Uso (requer ``python -m src.dados.segmentos``):
    python -m src.neural.pares_com_reviews artefatos/treino/pares_lim10f_neg3_A.parquet ...
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src import config
from src.dados.gerar_com_reviews import MAX_CHARS_REVIEW_PADRAO, SUBDIR_PADRAO, cortar_texto


def montar(texto_orig: str, revs: list[str]) -> str:
    """Mesma regra de ``gerar_com_reviews``: metadados + ' ' + reviews unidas por espaço."""
    if not revs:
        return texto_orig
    bloco = " ".join(revs)
    return f"{texto_orig} {bloco}" if texto_orig else bloco


def carregar_reviews_por_jogo(art: Path) -> tuple[dict[str, str], dict[str, list[tuple[int, str]]]]:
    base = pd.read_parquet(art / "catalogo.parquet", columns=["parent_asin", "texto"])
    texto_orig = dict(zip(base["parent_asin"].astype(str), base["texto"].fillna("").astype(str)))
    seg = pd.read_parquet(art / SUBDIR_PADRAO / "segmentos.parquet")
    seg = seg[seg["parte"] == "review"].sort_values(["parent_asin", "ordem"])
    revs: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for a, ts, t in zip(seg["parent_asin"].astype(str), seg["timestamp"].astype("int64"), seg["texto"].astype(str)):
        revs[a].append((int(ts), t))
    # conferência: remontar o catálogo com reviews inteiro
    com = pd.read_parquet(art / SUBDIR_PADRAO / "catalogo.parquet", columns=["parent_asin", "texto"])
    diverg = sum(montar(texto_orig[a], [t for _, t in revs.get(a, [])]) != t
                 for a, t in zip(com["parent_asin"].astype(str), com["texto"].fillna("").astype(str)))
    if diverg:
        raise ValueError(f"{diverg} jogos não batem com {SUBDIR_PADRAO}/catalogo.parquet")
    return texto_orig, revs


def adicionar_doc_rev(pares: pd.DataFrame, texto_orig: dict[str, str],
                      revs: dict[str, list[tuple[int, str]]]) -> tuple[pd.DataFrame, dict]:
    docs, achou = [], []
    for a, ts, texto in zip(pares["parent_asin"].astype(str), pares["timestamp"].astype("int64"),
                            pares["texto"].astype(str)):
        lista = revs.get(a, [])
        cortada, _ = cortar_texto(texto, MAX_CHARS_REVIEW_PADRAO)
        resto = [t for (t_ts, t) in lista if not (t_ts == int(ts) and t == cortada)]
        achou.append(len(resto) < len(lista))
        docs.append(montar(texto_orig[a], resto))
    out = pares.copy()
    out["doc_rev"] = docs
    out["review_no_doc"] = achou
    resumo = {"n_pares": len(out), "pares_com_a_propria_review_no_doc": int(sum(achou)),
              "frac": round(sum(achou) / max(1, len(out)), 4)}
    return out, resumo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pares", type=Path, nargs="+")
    a = ap.parse_args(argv)
    texto_orig, revs = carregar_reviews_por_jogo(config.ARTEFATOS)
    for p in a.pares:
        df, resumo = adicionar_doc_rev(pd.read_parquet(p), texto_orig, revs)
        destino = p.with_name(f"{p.stem}_rev.parquet")
        df.to_parquet(destino, index=False)
        resumo["origem"] = p.name
        destino.with_suffix(".json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
        print(json.dumps(resumo, ensure_ascii=False), "->", destino)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
