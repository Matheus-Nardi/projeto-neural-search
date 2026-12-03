"""Modo "sem cola" para o neural, com o mesmo protocolo da T09.

Uso: python -m src.neural.avaliar_sem_cola

Como na T09, só as consultas que citam o título (``cita_titulo``) mudam; as
demais mantêm o resultado original de ``bgem3_val``. Assim a diferença vem só
da remoção do título, e não de variação numérica da GPU entre execuções.

Grava:
    artefatos/sem_cola/resultados/bgem3_val_sem_cola.parquet (substitui o bruto)
    artefatos/sem_cola/comparacao_bgem3.{csv,parquet}
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.avaliacao.metricas import (
    N_BOOTSTRAP_PADRAO,
    SEED_PADRAO,
    IndiceDiversidadeTFIDF,
    avaliar_metodo,
    calcular_novidade_por_item,
)
from src.avaliacao.sem_cola import METRICAS, _bootstrap_pareado, _f, _series_por_consulta
from src.contratos import validar_dataframe, validar_parquet
from src.neural.modelo import NOME_MODELO

M = NOME_MODELO


def main() -> int:
    art = config.obter_artefatos()
    sc = art / "sem_cola"
    catalogo = validar_parquet(art / "catalogo.parquet", "catalogo")
    cons_val = validar_parquet(art / "consultas_val.parquet", "consultas")
    cons_sc = validar_parquet(sc / "consultas_val_sem_cola.parquet", "consultas")
    pop = validar_parquet(art / "popularidade.parquet", "popularidade")
    antes = validar_parquet(art / "resultados" / f"{M}_val.parquet", "resultados")
    bruto = validar_parquet(sc / "resultados" / f"{M}_val_sem_cola.parquet", "resultados")

    afetadas = set(cons_val.loc[cons_val["cita_titulo"], "query_id"].astype(str))
    depois = pd.concat(
        [antes[~antes["query_id"].isin(afetadas)], bruto[bruto["query_id"].isin(afetadas)]],
        ignore_index=True,
    ).sort_values(["query_id", "posicao"], kind="mergesort").reset_index(drop=True)
    validar_dataframe(depois, "resultados")
    depois.to_parquet(sc / "resultados" / f"{M}_val_sem_cola.parquet", index=False)

    idx_tfidf = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo)
    novidade = calcular_novidade_por_item(catalogo, pop)
    kw = dict(ks=(10, 100), n_bootstrap=N_BOOTSTRAP_PADRAO, seed=SEED_PADRAO,
              indice_tfidf=idx_tfidf, novidade_por_item=novidade)
    m_ant = avaliar_metodo(M, "val", catalogo, cons_val, pop, antes, **kw).set_index(["segmento", "metrica", "k"])
    m_dep = avaliar_metodo(M, "val", catalogo, cons_sc, pop, depois, **kw).set_index(["segmento", "metrica", "k"])

    cons_ord = cons_val.sort_values("query_id", kind="mergesort").reset_index(drop=True)
    mask = cons_ord["cita_titulo"].to_numpy(bool)
    s_ant = _series_por_consulta(cons_ord, antes, m_ant.reset_index())
    s_dep = _series_por_consulta(cons_ord, depois, m_dep.reset_index())

    linhas = []
    # Mesmas sementes da T09 (seed + 0 afetadas, seed + 100 todos).
    for grupo, seg, msk, off in (("afetadas", "com_titulo", mask, 0),
                                 ("todos", "todos", np.ones(len(cons_ord), bool), 100)):
        med, inf, sup = _bootstrap_pareado(s_dep[msk], s_ant[msk], N_BOOTSTRAP_PADRAO, SEED_PADRAO + off)
        for i, (metrica, k) in enumerate(METRICAS):
            ra, rd = m_ant.loc[(seg, metrica, k)], m_dep.loc[(seg, metrica, k)]
            va = float(ra["valor"])
            linhas.append({
                "grupo": grupo, "metodo": M, "metrica": metrica, "k": k,
                "n_consultas": int(ra["n_consultas"]),
                "antes": va, "antes_ic_inf": _f(ra["ic_inf"]), "antes_ic_sup": _f(ra["ic_sup"]),
                "depois": float(rd["valor"]), "depois_ic_inf": _f(rd["ic_inf"]), "depois_ic_sup": _f(rd["ic_sup"]),
                "diferenca": float(med[i]), "dif_ic_inf": _f(inf[i]), "dif_ic_sup": _f(sup[i]),
                "variacao_relativa_pct": 100.0 * float(med[i]) / va if va > 0 else None,
            })
    comp = pd.DataFrame(linhas)
    comp.to_csv(sc / f"comparacao_{M}.csv", index=False)
    comp.to_parquet(sc / f"comparacao_{M}.parquet", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(comp[["grupo", "metrica", "k", "n_consultas", "antes", "depois", "diferenca",
                    "dif_ic_inf", "dif_ic_sup", "variacao_relativa_pct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
