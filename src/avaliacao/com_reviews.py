"""Avaliação offline: catálogo com reviews do treino vs sem reviews (T15 / T15b).

Executa **somente na validação** (nunca lê o teste), comparando ``tfidf`` e
``bm25`` com os parâmetros atuais (sem retunar) entre:
- **sem reviews**: resultados oficiais ``artefatos/resultados/{metodo}_val.parquet``
  (com conferência de reprodução em amostra determinística de consultas);
- **com reviews**: mesmos motores apontando para ``artefatos/com_reviews_uteis/catalogo.parquet``
  (ou diretório passado via ``--com-reviews``).

Grava todas as saídas no diretório do experimento (padrão ``artefatos/com_reviews_uteis/``):
- ``resultados/{metodo}_val.parquet``
- ``comparacao.parquet`` e ``comparacao.csv``
- ``resumo.json`` (inclui conferências contra vazamento, SHA-256, tempos e latências)

Uso via CLI:
    python -m src.avaliacao.com_reviews
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.avaliacao.metricas import (
    N_BOOTSTRAP_PADRAO,
    SEED_PADRAO,
    SEGMENTOS,
    IndiceDiversidadeTFIDF,
    avaliar_metodo,
    bootstrap_ic_matriz,
    calcular_novidade_por_item,
    verificar_salvaguarda_sinteticos,
)
from src.busca._comum import resolver_dir_artefatos
from src.busca.bm25 import BuscadorBM25
from src.busca.gerar_resultados import resultados_para_dataframe
from src.busca.tfidf import BuscadorTFIDF
from src.contratos import Buscador, validar_dataframe, validar_parquet
from src.dados.gerar_com_reviews import SUBDIR_PADRAO

METODOS: tuple[str, ...] = ("tfidf", "bm25")
METRICAS: tuple[tuple[str, int], ...] = (
    ("recall", 10),
    ("recall", 100),
    ("ndcg", 10),
    ("mrr", 10),
)
MOTORES = {"tfidf": BuscadorTFIDF, "bm25": BuscadorBM25}
AMOSTRA_PADRAO: int = 1000
AQUECIMENTO_PADRAO: int = 20
TAMANHO_LOTE_PADRAO: int = 128


def _f(v: float) -> float | None:
    return None if pd.isna(v) else float(v)


def _indices_amostra(n_total: int, tamanho: int, seed: int) -> list[int]:
    """Seleciona índices ordenados sem reposição de forma determinística."""
    if n_total <= 0 or tamanho <= 0:
        return []
    if tamanho >= n_total:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=tamanho, replace=False))


def _medir_latencia_e_buscar_amostra(
    motor: Buscador,
    qids: list[str],
    textos: list[str],
    k: int,
    *,
    aquecimento: int = AQUECIMENTO_PADRAO,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mede latência por consulta com ``motor.buscar(texto, k)`` uma a uma.

    Usa exatamente o mesmo procedimento nas versões sem e com reviews:
    aquecimento curto fora da medição + coleta do tempo individual de cada
    consulta via ``time.perf_counter()``.
    """
    if not textos:
        return resultados_para_dataframe([], []), {
            "n_consultas": 0,
            "n_aquecimento": 0,
            "tempo_total_s": 0.0,
            "latencia_media_ms": 0.0,
            "latencia_p50_ms": 0.0,
            "latencia_p95_ms": 0.0,
        }

    n_aq = min(aquecimento, len(textos))
    for i in range(n_aq):
        motor.buscar(textos[i], k)

    gc.collect()
    listas = []
    tempos_ms = np.empty(len(textos), dtype=np.float64)
    t_geral = time.perf_counter()
    for i, texto in enumerate(textos):
        t0 = time.perf_counter()
        res = motor.buscar(texto, k)
        tempos_ms[i] = (time.perf_counter() - t0) * 1000.0
        listas.append(res)
    tempo_total_s = time.perf_counter() - t_geral

    df = resultados_para_dataframe(qids, listas)
    validar_dataframe(df, "resultados")
    p50, p95 = np.percentile(tempos_ms, [50, 95])
    stats = {
        "n_consultas": len(textos),
        "n_aquecimento": n_aq,
        "tempo_total_s": round(float(tempo_total_s), 4),
        "latencia_media_ms": round(float(tempos_ms.mean()), 4),
        "latencia_p50_ms": round(float(p50), 4),
        "latencia_p95_ms": round(float(p95), 4),
    }
    return df, stats


def _rodar_em_lotes(
    motor: Buscador,
    qids: list[str],
    textos: list[str],
    k: int,
    lote: int,
) -> tuple[pd.DataFrame, float]:
    """Executa ``motor`` sobre todas as consultas em lotes mantendo pico de RAM baixo."""
    if not textos:
        return resultados_para_dataframe([], []), 0.0

    partes = []
    t0 = time.perf_counter()
    for i in range(0, len(textos), lote):
        bq = qids[i : i + lote]
        bt = textos[i : i + lote]
        if hasattr(motor, "buscar_lote"):
            listas = motor.buscar_lote(bt, k, tamanho_lote=lote)
        else:
            listas = [motor.buscar(t, k) for t in bt]
        partes.append(resultados_para_dataframe(bq, listas))
    tempo_s = time.perf_counter() - t0
    df = pd.concat(partes, ignore_index=True)
    validar_dataframe(df, "resultados")
    return df, tempo_s


def conferir_reproducao(
    metodo: str,
    oficial: pd.DataFrame,
    recalculado: pd.DataFrame,
    df_calc: pd.DataFrame | None = None,
    df_of: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Confere se o motor atual reproduz ``resultados/{metodo}_val.parquet`` na amostra."""
    of = oficial.sort_values(["query_id", "posicao"], kind="mergesort").reset_index(drop=True)
    rec = recalculado.sort_values(["query_id", "posicao"], kind="mergesort").reset_index(drop=True)
    mesmo_tam = len(of) == len(rec)
    ranking_ok = mesmo_tam and (
        len(of) == 0
        or of[["query_id", "posicao", "parent_asin"]]
        .astype(str)
        .equals(rec[["query_id", "posicao", "parent_asin"]].astype(str))
    )
    max_diff = (
        float(np.abs(of["score"].to_numpy(float) - rec["score"].to_numpy(float)).max())
        if (mesmo_tam and len(of))
        else (0.0 if mesmo_tam else float("inf"))
    )

    metricas_ok = None
    if df_calc is not None and df_of is not None:
        sub = df_of[(df_of["split"] == "val") & (df_of["metodo"] == metodo)]
        if not sub.empty:
            idx_of = sub.set_index(["segmento", "metrica", "k"])["valor"]
            idx_calc = df_calc.set_index(["segmento", "metrica", "k"])["valor"]
            metricas_ok = all(
                abs(float(idx_of.loc[(seg, m, k)]) - float(idx_calc.loc[(seg, m, k)])) <= 1e-9
                for seg in SEGMENTOS
                for m, k in METRICAS
                if (seg, m, k) in idx_of.index and (seg, m, k) in idx_calc.index
            )

    return {
        "metodo": metodo,
        "n_consultas_amostra": int(of["query_id"].nunique()) if not of.empty else 0,
        "n_linhas_oficial": len(of),
        "n_linhas_recalculado": len(rec),
        "ranking_identico": bool(ranking_ok),
        "max_diff_score": max_diff,
        "scores_compativeis": bool(max_diff <= 1e-5),
        "metricas_batem_oficial": metricas_ok,
    }


def verificar_consultas_contidas(
    consultas: pd.DataFrame,
    catalogo: pd.DataFrame,
    *,
    max_exemplos: int = 10,
) -> dict[str, Any]:
    """Conta consultas cujo texto aparece literalmente no item correto ou em qualquer item.

    A busca global é 100% exata: qualquer substring literal ``q`` contendo um token
    interno separado por espaços (``" " + w + " "``) obrigatoriamente aparece nos
    documentos que contêm ``w`` em ``doc.split(" ")``. Indexamos apenas os tokens
    internos presentes nas consultas para manter memória e tempo muito baixos.
    """
    asins_cat = catalogo["parent_asin"].astype(str).tolist()
    textos_cat = catalogo["texto"].fillna("").astype(str).tolist()
    texto_por_asin = dict(zip(asins_cat, textos_cat, strict=True))

    qids = consultas["query_id"].astype(str).tolist()
    q_asins = consultas["parent_asin"].astype(str).tolist()
    q_textos = consultas["texto"].fillna("").astype(str).tolist()
    q_ts = consultas["timestamp"].astype(int).tolist()

    # 1. Contenção no item correto (checagem direta O(N_consultas)).
    n_correto = 0
    exemplos_correto: list[dict[str, Any]] = []
    for qid, asin, qt, ts in zip(qids, q_asins, q_textos, q_ts, strict=True):
        if qt and qt in texto_por_asin.get(asin, ""):
            n_correto += 1
            if len(exemplos_correto) < max_exemplos:
                exemplos_correto.append(
                    {
                        "query_id": qid,
                        "parent_asin": asin,
                        "timestamp": ts,
                        "trecho": qt[:160],
                    }
                )

    # 2. Contenção em qualquer item do catálogo (índice invertido exato de tokens internos).
    tokens_internos_por_q: list[list[str]] = []
    vocab_alvo: set[str] = set()
    for qt in q_textos:
        partes = qt.split(" ")
        internos = [p for p in partes[1:-1] if p] if len(partes) >= 3 else []
        unicos = list(dict.fromkeys(internos))
        tokens_internos_por_q.append(unicos)
        vocab_alvo.update(unicos)

    postings: dict[str, list[int]] = defaultdict(list)
    if vocab_alvo:
        for idx_doc, doc in enumerate(textos_cat):
            if not doc:
                continue
            for tok in set(doc.split(" ")):
                if tok in vocab_alvo:
                    postings[tok].append(idx_doc)

    n_qualquer = 0
    exemplos_qualquer: list[dict[str, Any]] = []
    for qid, asin_q, qt, ts, internos in zip(
        qids, q_asins, q_textos, q_ts, tokens_internos_por_q, strict=True
    ):
        if not qt:
            continue
        if internos:
            # Escolhe o token interno mais raro; se algum não existe em nenhum doc, é impossível conter qt.
            raro = min(internos, key=lambda t: len(postings.get(t, ())))
            candidatos = postings.get(raro, ())
            if not candidatos:
                continue
            # Interseção com o 2º token interno mais raro (quando há) para enxugar ainda mais.
            if len(internos) >= 2 and len(candidatos) > 16:
                ordenados = sorted(internos, key=lambda t: len(postings.get(t, ())))
                c1 = postings.get(ordenados[0], ())
                c2 = set(postings.get(ordenados[1], ()))
                candidatos = [d for d in c1 if d in c2]
        else:
            candidatos = range(len(textos_cat))

        encontrado_asin: str | None = None
        for idx_doc in candidatos:
            if qt in textos_cat[idx_doc]:
                encontrado_asin = asins_cat[idx_doc]
                break
        if encontrado_asin is not None:
            n_qualquer += 1
            if len(exemplos_qualquer) < max_exemplos:
                exemplos_qualquer.append(
                    {
                        "query_id": qid,
                        "parent_asin_consulta": asin_q,
                        "parent_asin_encontrado": encontrado_asin,
                        "mesmo_item": asin_q == encontrado_asin,
                        "timestamp": ts,
                        "trecho": qt[:160],
                    }
                )

    return {
        "n_consultas": len(qids),
        "contidas_item_correto": n_correto,
        "contidas_qualquer_item": n_qualquer,
        "exemplos_item_correto": exemplos_correto,
        "exemplos_qualquer_item": exemplos_qualquer,
    }


def _mascaras_segmentos(cons_ord: pd.DataFrame) -> dict[str, np.ndarray]:
    n = len(cons_ord)
    item_novo = cons_ord["item_novo"].to_numpy(dtype=bool)
    cita_titulo = cons_ord["cita_titulo"].to_numpy(dtype=bool)
    return {
        "todos": np.ones(n, dtype=bool),
        "item_conhecido": ~item_novo,
        "item_novo": item_novo,
        "com_titulo": cita_titulo,
        "sem_titulo": ~cita_titulo,
    }


def _series_por_consulta(
    cons_ord: pd.DataFrame,
    res: pd.DataFrame,
    df_met: pd.DataFrame,
) -> np.ndarray:
    """Matriz ``(n, 4)`` por consulta para o bootstrap pareado, conferida contra ``avaliar_metodo``."""
    if cons_ord.empty:
        return np.zeros((0, len(METRICAS)))
    pos = (
        cons_ord[["query_id", "parent_asin"]]
        .merge(res[["query_id", "parent_asin", "posicao"]], how="left")["posicao"]
        .fillna(0)
        .to_numpy(np.int32)
    )
    pos_f = pos.astype(np.float64)
    cols = []
    for metrica, k in METRICAS:
        ok = (pos > 0) & (pos <= k)
        p = np.where(ok, pos_f, 1.0)
        if metrica == "recall":
            cols.append(ok.astype(np.float64))
        elif metrica == "ndcg":
            cols.append(np.where(ok, 1.0 / np.log2(p + 1.0), 0.0))
        else:
            cols.append(np.where(ok, 1.0 / p, 0.0))
    mat = np.column_stack(cols)

    idx = df_met.set_index(["segmento", "metrica", "k"])["valor"]
    mascaras = _mascaras_segmentos(cons_ord)
    for seg, mask in mascaras.items():
        if np.any(mask):
            for i, (m, k) in enumerate(METRICAS):
                assert abs(float(idx.loc[(seg, m, k)]) - float(mat[mask, i].mean())) < 1e-12
    return mat


def _bootstrap_pareado(
    a: np.ndarray,
    b: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Média e IC 95% pareado de ``a - b`` reutilizando ``metricas.bootstrap_ic_matriz``."""
    dif = a - b
    if len(dif) == 0:
        return (
            np.zeros(dif.shape[1]),
            np.full(dif.shape[1], np.nan),
            np.full(dif.shape[1], np.nan),
        )
    inf, sup = bootstrap_ic_matriz(dif, n_bootstrap=n_bootstrap, nivel=0.95, seed=seed)
    return dif.mean(axis=0), inf, sup


def _conferir_colunas_inalteradas(orig: pd.DataFrame, aum: pd.DataFrame) -> bool:
    """Confere que todas as colunas do catálogo exceto ``texto`` não mudaram."""
    cols = [c for c in orig.columns if c != "texto"]
    if list(orig.columns) != list(aum.columns) or len(orig) != len(aum):
        return False
    return orig[cols].reset_index(drop=True).equals(aum[cols].reset_index(drop=True))


def executar_experimento_com_reviews(
    *,
    dir_artefatos: Path | None = None,
    dir_com_reviews: Path | None = None,
    metodos: tuple[str, ...] | list[str] = METODOS,
    amostra_conferencia: int = AMOSTRA_PADRAO,
    aquecimento_latencia: int = AQUECIMENTO_PADRAO,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    n_bootstrap: int = N_BOOTSTRAP_PADRAO,
    seed: int = SEED_PADRAO,
    salvar: bool = True,
) -> dict[str, Any]:
    """Avalia ``tfidf`` e ``bm25`` com e sem reviews do treino somente na validação."""
    inicio_total = time.perf_counter()
    art = resolver_dir_artefatos(dir_artefatos)
    saida = (
        Path(dir_com_reviews).expanduser().resolve()
        if dir_com_reviews is not None
        else (art / SUBDIR_PADRAO).resolve()
    )
    if saida in (art, (art / "resultados").resolve()):
        raise ValueError("A saída não pode sobrescrever artefatos/ nem artefatos/resultados/.")

    catalogo_orig = validar_parquet(art / "catalogo.parquet", "catalogo")
    caminho_catalogo_com = saida / "catalogo.parquet"
    catalogo_com = validar_parquet(caminho_catalogo_com, "catalogo")
    sha256_catalogo_com = hashlib.sha256(caminho_catalogo_com.read_bytes()).hexdigest()
    cons_val = validar_parquet(art / "consultas_val.parquet", "consultas")
    pop = validar_parquet(art / "popularidade.parquet", "popularidade")
    res_sem = {
        m: validar_parquet(art / "resultados" / f"{m}_val.parquet", "resultados")
        for m in metodos
    }
    verificar_salvaguarda_sinteticos(
        art,
        {
            "catalogo": catalogo_orig,
            "catalogo_com_reviews": catalogo_com,
            "consultas_val": cons_val,
            "popularidade": pop,
            **res_sem,
        },
    )
    met_of = (
        validar_parquet(art / "metricas.parquet", "metricas")
        if (art / "metricas.parquet").exists()
        else None
    )

    geracao_path = saida / "geracao.json"
    info_geracao = (
        json.loads(geracao_path.read_text(encoding="utf-8"))
        if geracao_path.exists()
        else None
    )

    # 1. Conferências obrigatórias contra vazamento e cobertura nas consultas de validação.
    colunas_iguais = _conferir_colunas_inalteradas(catalogo_orig, catalogo_com)
    if not colunas_iguais:
        raise ValueError(
            "Catálogo aumentado alterou colunas fora de 'texto' ou a ordem dos itens."
        )

    mask_item_com_rev = (
        catalogo_com["texto"].fillna("").astype(str).to_numpy()
        != catalogo_orig["texto"].fillna("").astype(str).to_numpy()
    )
    asins_com_rev = set(
        catalogo_orig.loc[mask_item_com_rev, "parent_asin"].astype(str).tolist()
    )

    menor_ts_val = int(cons_val["timestamp"].min()) if not cons_val.empty else None
    maior_ts_idx = (
        info_geracao["temporal"]["maior_timestamp_indexado"]
        if info_geracao is not None
        else None
    )
    isolamento_temporal_ok = (
        (maior_ts_idx is None or maior_ts_idx < config.TS_FIM_TREINO)
        and (menor_ts_val is None or config.TS_FIM_TREINO <= menor_ts_val)
    )

    contencao_aumentado = verificar_consultas_contidas(cons_val, catalogo_com)
    contencao_original = verificar_consultas_contidas(cons_val, catalogo_orig)

    cons_ord = cons_val.sort_values("query_id", kind="mergesort").reset_index(drop=True)
    mascaras_ord = _mascaras_segmentos(cons_ord)
    alvo_tem_review = cons_ord["parent_asin"].astype(str).isin(asins_com_rev).to_numpy(bool)
    cobertura_consultas_por_segmento = {}
    for seg in SEGMENTOS:
        m_seg = mascaras_ord[seg]
        n_seg = int(m_seg.sum())
        n_com = int((m_seg & alvo_tem_review).sum())
        cobertura_consultas_por_segmento[seg] = {
            "n_consultas": n_seg,
            "alvo_com_review_indexada": n_com,
            "pct_alvo_com_review_indexada": round(100.0 * n_com / n_seg, 2) if n_seg else 0.0,
        }

    # 2. Amostra fixa de consultas para conferência do 'sem reviews' e medição pareada de latência.
    idx_amostra = _indices_amostra(len(cons_ord), amostra_conferencia, seed)
    qids_amostra = [str(cons_ord["query_id"].iloc[i]) for i in idx_amostra]
    textos_amostra = [str(cons_ord["texto"].iloc[i]) for i in idx_amostra]
    qids_amostra_set = set(qids_amostra)

    qids_todos = cons_ord["query_id"].astype(str).tolist()
    textos_todos = cons_ord["texto"].astype(str).tolist()

    if salvar:
        (saida / "resultados").mkdir(parents=True, exist_ok=True)

    # 3. Executa um motor por vez (sem reviews -> libera -> com reviews -> libera).
    res_com: dict[str, pd.DataFrame] = {}
    res_recalc_amostra: dict[str, pd.DataFrame] = {}
    desempenho: dict[str, dict[str, Any]] = {}

    for m in metodos:
        desempenho[m] = {}

        # 3a. Versão 'sem reviews': mede construção + latência na amostra e confere reprodução.
        gc.collect()
        motor_sem = MOTORES[m](art)
        tempo_const_sem = float(motor_sem.tempo_construcao_s)
        df_amostra_sem, lat_sem = _medir_latencia_e_buscar_amostra(
            motor_sem,
            qids_amostra,
            textos_amostra,
            config.TOP_K_PADRAO,
            aquecimento=aquecimento_latencia,
        )
        res_recalc_amostra[m] = df_amostra_sem
        desempenho[m]["sem_reviews"] = {
            "tempo_construcao_s": round(tempo_const_sem, 4),
            "amostra_unitaria": lat_sem,
        }
        del motor_sem
        gc.collect()

        # 3b. Versão 'com reviews': mede construção + latência na mesma amostra e gera val completo.
        motor_com = MOTORES[m](saida)
        tempo_const_com = float(motor_com.tempo_construcao_s)
        _, lat_com = _medir_latencia_e_buscar_amostra(
            motor_com,
            qids_amostra,
            textos_amostra,
            config.TOP_K_PADRAO,
            aquecimento=aquecimento_latencia,
        )
        df_com, tempo_busca_completo_s = _rodar_em_lotes(
            motor_com,
            qids_todos,
            textos_todos,
            config.TOP_K_PADRAO,
            tamanho_lote,
        )
        del motor_com
        gc.collect()

        res_com[m] = df_com
        desempenho[m]["com_reviews"] = {
            "tempo_construcao_s": round(tempo_const_com, 4),
            "amostra_unitaria": lat_com,
            "busca_val_completa_s": round(float(tempo_busca_completo_s), 4),
            "latencia_val_completa_ms": round(
                (tempo_busca_completo_s / len(textos_todos) * 1000.0) if textos_todos else 0.0,
                4,
            ),
        }
        if salvar:
            df_com.to_parquet(saida / "resultados" / f"{m}_val.parquet", index=False)

    # 4. Avaliação com src/avaliacao/metricas.py usando o catálogo ORIGINAL nas duas versões.
    idx_tfidf_orig = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo_orig)
    novidade_orig = calcular_novidade_por_item(catalogo_orig, pop)

    conferencias: dict[str, Any] = {}
    linhas_comp: list[dict[str, Any]] = []
    metricas_lista: list[dict[str, Any]] = []

    for m in metodos:
        m_sem = avaliar_metodo(
            m,
            "val",
            catalogo_orig,
            cons_val,
            pop,
            res_sem[m],
            ks=(10, 100),
            n_bootstrap=n_bootstrap,
            seed=seed,
            indice_tfidf=idx_tfidf_orig,
            novidade_por_item=novidade_orig,
        )
        m_com = avaliar_metodo(
            m,
            "val",
            catalogo_orig,
            cons_val,
            pop,
            res_com[m],
            ks=(10, 100),
            n_bootstrap=n_bootstrap,
            seed=seed,
            indice_tfidf=idx_tfidf_orig,
            novidade_por_item=novidade_orig,
        )

        of_amostra = res_sem[m][res_sem[m]["query_id"].astype(str).isin(qids_amostra_set)]
        conferencias[m] = conferir_reproducao(
            m,
            of_amostra,
            res_recalc_amostra[m],
            m_sem,
            met_of,
        )

        s_sem = _series_por_consulta(cons_ord, res_sem[m], m_sem)
        s_com = _series_por_consulta(cons_ord, res_com[m], m_com)

        isem = m_sem.set_index(["segmento", "metrica", "k"])
        icom = m_com.set_index(["segmento", "metrica", "k"])

        for idx_seg, seg in enumerate(SEGMENTOS):
            mask = mascaras_ord[seg]
            d_med, d_inf, d_sup = _bootstrap_pareado(
                s_com[mask],
                s_sem[mask],
                n_bootstrap,
                seed + idx_seg,
            )
            for i, (metrica, k) in enumerate(METRICAS):
                rs = isem.loc[(seg, metrica, k)]
                rc = icom.loc[(seg, metrica, k)]
                vs = float(rs["valor"])
                vc = float(rc["valor"])
                linhas_comp.append(
                    {
                        "metodo": m,
                        "segmento": seg,
                        "metrica": metrica,
                        "k": k,
                        "n_consultas": int(rs["n_consultas"]),
                        "sem_reviews": vs,
                        "sem_ic_inf": _f(rs["ic_inf"]),
                        "sem_ic_sup": _f(rs["ic_sup"]),
                        "com_reviews": vc,
                        "com_ic_inf": _f(rc["ic_inf"]),
                        "com_ic_sup": _f(rc["ic_sup"]),
                        "diferenca": float(d_med[i]),
                        "dif_ic_inf": _f(d_inf[i]),
                        "dif_ic_sup": _f(d_sup[i]),
                        "variacao_relativa_pct": (100.0 * float(d_med[i]) / vs) if vs > 0 else None,
                    }
                )

            # Métricas auxiliares de qualidade da lista (catálogo original) para todos
            if seg == "todos":
                for met_aux in ("cobertura", "novidade", "diversidade"):
                    for k in (10, 100):
                        rs = isem.loc[(seg, met_aux, k)]
                        rc = icom.loc[(seg, met_aux, k)]
                        metricas_lista.append(
                            {
                                "metodo": m,
                                "segmento": seg,
                                "metrica": met_aux,
                                "k": k,
                                "sem_reviews": float(rs["valor"]),
                                "com_reviews": float(rc["valor"]),
                                "diferenca": float(rc["valor"]) - float(rs["valor"]),
                            }
                        )

    conferencias_vazamento = {
        "colunas_catalogo_inalteradas": colunas_iguais,
        "temporal": {
            "maior_timestamp_indexado": maior_ts_idx,
            "ts_fim_treino": config.TS_FIM_TREINO,
            "menor_timestamp_val": menor_ts_val,
            "isolamento_temporal_ok": isolamento_temporal_ok,
        },
        "treino_vs_catalogo": (
            {
                "reviews_treino_dedup": info_geracao["contagens"]["reviews_treino_dedup"],
                "soma_n_reviews_treino_catalogo": int(catalogo_orig["n_reviews_treino"].sum()),
                "bate": (
                    info_geracao["contagens"]["reviews_treino_dedup"]
                    == int(catalogo_orig["n_reviews_treino"].sum())
                ),
            }
            if info_geracao is not None
            else None
        ),
        "consultas_contidas_aumentado": contencao_aumentado,
        "consultas_contidas_original": contencao_original,
        "jogos_com_review_indexada": int(mask_item_com_rev.sum()),
        "total_jogos": len(catalogo_orig),
        "cobertura_consultas_por_segmento": cobertura_consultas_por_segmento,
    }

    resumo: dict[str, Any] = {
        "split": "val",
        "dir_artefatos": str(art),
        "dir_saida": str(saida),
        "sha256_catalogo": sha256_catalogo_com,
        "procedimento_latencia": (
            f"Um motor por vez com gc.collect() entre execuções; construção medida por "
            f"tempo_construcao_s (carregamento do catálogo + indexação); latência medida "
            f"com motor.buscar(texto, {config.TOP_K_PADRAO}) uma consulta por vez sobre a "
            f"mesma amostra determinística de {len(qids_amostra)} consultas de validação "
            f"(seed={seed}), após {min(aquecimento_latencia, len(qids_amostra))} consultas de aquecimento."
        ),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "geracao": info_geracao,
        "conferencias_vazamento": conferencias_vazamento,
        "conferencia_sem_reviews": conferencias,
        "desempenho": desempenho,
        "comparacao": linhas_comp,
        "metricas_lista": metricas_lista,
        "tempo_total_s": round(time.perf_counter() - inicio_total, 2),
    }

    if salvar:
        df_comp = pd.DataFrame(linhas_comp)
        df_comp.to_parquet(saida / "comparacao.parquet", index=False)
        df_comp.to_csv(saida / "comparacao.csv", index=False)
        (saida / "resumo.json").write_text(
            json.dumps(resumo, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return resumo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Avalia TF-IDF e BM25 sem reviews vs com reviews do treino na validação (T15)."
    )
    parser.add_argument("--artefatos", type=Path, default=None)
    parser.add_argument("--com-reviews", type=Path, default=None)
    parser.add_argument(
        "--metodos",
        nargs="+",
        default=list(METODOS),
        choices=list(METODOS),
    )
    parser.add_argument("--amostra-conferencia", type=int, default=AMOSTRA_PADRAO)
    parser.add_argument("--aquecimento", type=int, default=AQUECIMENTO_PADRAO)
    parser.add_argument("--tamanho-lote", type=int, default=TAMANHO_LOTE_PADRAO)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP_PADRAO)
    parser.add_argument("--seed", type=int, default=SEED_PADRAO)
    parser.add_argument("--json", action="store_true", dest="saida_json")
    args = parser.parse_args(argv)

    resumo = executar_experimento_com_reviews(
        dir_artefatos=args.artefatos,
        dir_com_reviews=args.com_reviews,
        metodos=args.metodos,
        amostra_conferencia=args.amostra_conferencia,
        aquecimento_latencia=args.aquecimento,
        tamanho_lote=args.tamanho_lote,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    if args.saida_json:
        print(json.dumps(resumo, ensure_ascii=False, indent=2))
    else:
        cv = resumo["conferencias_vazamento"]
        print("Isolamento temporal:", cv["temporal"])
        print("Consultas contidas (aumentado):", {
            k: cv["consultas_contidas_aumentado"][k]
            for k in ("contidas_item_correto", "contidas_qualquer_item")
        })
        print(
            "Conferência sem reviews:",
            {
                m: (c["ranking_identico"], c["max_diff_score"], c["metricas_batem_oficial"])
                for m, c in resumo["conferencia_sem_reviews"].items()
            },
        )
        print("\nDesempenho (construção e latência média na amostra):")
        for m, d in resumo["desempenho"].items():
            s = d["sem_reviews"]
            c = d["com_reviews"]
            print(
                f"  {m}: construção {s['tempo_construcao_s']:.2f}s -> {c['tempo_construcao_s']:.2f}s | "
                f"latência média {s['amostra_unitaria']['latencia_media_ms']:.3f}ms -> "
                f"{c['amostra_unitaria']['latencia_media_ms']:.3f}ms"
            )
        print("\nComparação (validação):")
        print(
            pd.DataFrame(resumo["comparacao"])[
                ["metodo", "segmento", "metrica", "k", "sem_reviews", "com_reviews", "diferenca", "dif_ic_inf", "dif_ic_sup"]
            ]
            .round(4)
            .to_string(index=False)
        )
        print(f"\nTempo total: {resumo['tempo_total_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
