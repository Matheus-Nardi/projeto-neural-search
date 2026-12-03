"""Sem reviews × com reviews para os modelos neurais (validação), no mesmo formato da T15.

A página ``/metricas`` compara cada método com o catálogo sem e com reviews do treino. A T15 gerou essa
comparação para TF-IDF e BM25 (``com_reviews_uteis/comparacao.parquet``); este script faz o mesmo para o
BGE-M3 base (``bge``) e o ajustado (``bge_ft2``), a partir dos top 100 já exportados, com as mesmas métricas
oficiais, segmentos e bootstrap pareado. Grava ``com_reviews_uteis/comparacao_neural.parquet`` (não mexe no
arquivo da T15). Só validação.

Uso: python -m src.avaliacao.comparacao_neural
"""

from __future__ import annotations

import pandas as pd

from src import config
from src.avaliacao.com_reviews import (METRICAS, _bootstrap_pareado, _f, _mascaras_segmentos,
                                       _series_por_consulta)
from src.avaliacao.metricas import (N_BOOTSTRAP_PADRAO, SEED_PADRAO, SEGMENTOS, IndiceDiversidadeTFIDF,
                                    avaliar_metodo, calcular_novidade_por_item)

METODOS = ("bge", "bge_ft2")


def main() -> int:
    art = config.ARTEFATOS
    cat = pd.read_parquet(art / "catalogo.parquet").sort_values("parent_asin").reset_index(drop=True)
    cons = pd.read_parquet(art / "consultas_val.parquet")
    popu = pd.read_parquet(art / "popularidade.parquet")
    ind, nov = IndiceDiversidadeTFIDF.a_partir_do_catalogo(cat), calcular_novidade_por_item(cat, popu)
    cons_ord = cons.sort_values("query_id", kind="mergesort").reset_index(drop=True)
    mascaras = _mascaras_segmentos(cons_ord)
    linhas = []
    for m in METODOS:
        res = {v: pd.read_parquet(art / "resultados" / f"{m}{s}_val.parquet").astype({"query_id": str, "parent_asin": str})
               for v, s in (("sem", ""), ("com", "_reviews"))}
        met = {v: avaliar_metodo(m, "val", cat, cons, popu, r, indice_tfidf=ind, novidade_por_item=nov) for v, r in res.items()}
        ser = {v: _series_por_consulta(cons_ord, res[v], met[v]) for v in res}
        isem, icom = (met[v].set_index(["segmento", "metrica", "k"]) for v in ("sem", "com"))
        for i_seg, seg in enumerate(SEGMENTOS):
            mask = mascaras[seg]
            d, inf, sup = _bootstrap_pareado(ser["com"][mask], ser["sem"][mask], N_BOOTSTRAP_PADRAO, SEED_PADRAO + i_seg)
            for i, (metrica, k) in enumerate(METRICAS):
                rs, rc = isem.loc[(seg, metrica, k)], icom.loc[(seg, metrica, k)]
                vs = float(rs["valor"])
                linhas.append({"metodo": m, "segmento": seg, "metrica": metrica, "k": k, "n_consultas": int(rs["n_consultas"]),
                               "sem_reviews": vs, "sem_ic_inf": _f(rs["ic_inf"]), "sem_ic_sup": _f(rs["ic_sup"]),
                               "com_reviews": float(rc["valor"]), "com_ic_inf": _f(rc["ic_inf"]), "com_ic_sup": _f(rc["ic_sup"]),
                               "diferenca": float(d[i]), "dif_ic_inf": _f(inf[i]), "dif_ic_sup": _f(sup[i]),
                               "variacao_relativa_pct": (100.0 * float(d[i]) / vs) if vs > 0 else None})
        print(m, "ok", flush=True)
    df = pd.DataFrame(linhas)
    df.to_parquet(art / "com_reviews_uteis" / "comparacao_neural.parquet", index=False)
    print(df[(df.segmento == "todos") & (df.k == 100)][["metodo", "sem_reviews", "com_reviews", "diferenca", "dif_ic_inf", "dif_ic_sup"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
