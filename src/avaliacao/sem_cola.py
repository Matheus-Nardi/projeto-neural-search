"""Modo "sem cola" — mede quanto os motores dependem do título na consulta (T09).

Somente validação (nunca lê o teste). Grava tudo em ``artefatos/sem_cola/``,
sem sobrescrever nenhum arquivo já existente em ``artefatos/``.

Uso: python -m src.avaliacao.sem_cola
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import config
from src.avaliacao.metricas import (
    N_BOOTSTRAP_PADRAO,
    SEED_PADRAO,
    IndiceDiversidadeTFIDF,
    avaliar_metodo,
    bootstrap_ic_matriz,
    calcular_novidade_por_item,
    verificar_salvaguarda_sinteticos,
)
from src.busca._comum import resolver_dir_artefatos
from src.busca.bm25 import BuscadorBM25
from src.busca.gerar_resultados import resultados_para_dataframe
from src.busca.popularidade import BuscadorPopularidade
from src.busca.tfidf import BuscadorTFIDF
from src.contratos import Buscador, validar_dataframe, validar_parquet
from src.dados.texto import consulta_cita_titulo, limpar_html, limpar_titulo, normalizar_texto

METODOS = ("popularidade", "tfidf", "bm25")
METRICAS = (("recall", 100), ("ndcg", 10), ("recall", 10), ("mrr", 10))
MOTORES = {"popularidade": BuscadorPopularidade, "tfidf": BuscadorTFIDF, "bm25": BuscadorBM25}
_RE_TOKEN = re.compile(r"[^\W_]", re.UNICODE)


def _tokens_com_span(texto: str) -> list[tuple[str, int, int]]:
    """Tokens no critério de ``normalizar_texto``, com ``[inicio, fim)`` no original."""
    saida, buf, ini, fim = [], [], -1, -1
    for i, ch in enumerate(texto):
        if ch in ("'", "\u2019"):
            continue
        for c in ch.lower():
            if _RE_TOKEN.match(c):
                if not buf:
                    ini = i
                buf.append(c)
                fim = i + 1
            elif buf:
                saida.append(("".join(buf), ini, fim))
                buf.clear()
    if buf:
        saida.append(("".join(buf), ini, fim))
    return saida


def _juntar_emenda(esq: str, dir_: str) -> str:
    """Ajusta espaços só no ponto do corte, preservando o resto do texto original."""
    if not esq:
        return dir_.lstrip()
    if not dir_:
        return esq.rstrip()
    if esq[-1].isspace() and dir_[0].isspace():
        return esq.rstrip() + " " + dir_.lstrip()
    if esq[-1].isspace() and dir_[0] in ",.;:!?)]}":
        return esq.rstrip() + dir_
    if esq[-1] in "([{" and dir_[0].isspace():
        return esq + dir_.lstrip()
    return f"{esq} {dir_}" if (esq[-1].isalnum() and dir_[0].isalnum()) else esq + dir_


def remover_titulo(texto: str, titulo: str) -> str:
    """Remove o título limpo de ``texto`` usando o mesmo critério da T01."""
    titulo_limpo = limpar_titulo(titulo)
    if not texto or not titulo_limpo or not consulta_cita_titulo(texto, titulo):
        return texto
    alvo, atual = titulo_limpo.split(), texto
    m = len(alvo)
    for _ in range(16):
        toks = _tokens_com_span(atual)
        pals = [t[0] for t in toks]
        spans = [(toks[j][1], toks[j + m - 1][2]) for j in range(len(pals) - m + 1) if pals[j : j + m] == alvo]
        if not spans:
            sem_html = limpar_html(atual)
            if sem_html != atual:
                atual = sem_html
                continue
            break
        mesclados: list[tuple[int, int]] = []
        for s, e in spans:
            if mesclados and s <= mesclados[-1][1]:
                mesclados[-1] = (mesclados[-1][0], max(mesclados[-1][1], e))
            else:
                mesclados.append((s, e))
        novo = atual[: mesclados[0][0]]
        for idx, (_, e) in enumerate(mesclados):
            prox = mesclados[idx + 1][0] if idx + 1 < len(mesclados) else len(atual)
            novo = _juntar_emenda(novo, atual[e:prox])
        atual = novo.strip()
        if not consulta_cita_titulo(atual, titulo):
            break
    return atual


def medir_mencoes_parciais(antes: pd.DataFrame, depois: pd.DataFrame, titulos: dict[str, str]) -> dict:
    """Conta menções parciais (palavra significativa, bigrama do título ou sigla) pós-remoção."""
    n, c_pal, c_big, c_sig, c_uni = len(depois), 0, 0, 0, 0
    exemplos: dict[str, list[dict]] = {"bigrama": [], "palavra": [], "sigla": []}
    for ra, rd in zip(antes.itertuples(index=False), depois.itertuples(index=False), strict=True):
        tit = titulos[str(rd.parent_asin)]
        toks_t = limpar_titulo(tit).split()
        norm = normalizar_texto(str(rd.texto))
        toks_d, esp = set(norm.split()), f" {norm} "

        pals = [t for t in dict.fromkeys(toks_t) if len(t) >= 3 and not t.isdigit() and t not in ENGLISH_STOP_WORDS and t in toks_d]
        bigs = list(dict.fromkeys(
            f"{toks_t[i]} {toks_t[i + 1]}" for i in range(len(toks_t) - 1)
            if (toks_t[i] not in ENGLISH_STOP_WORDS or toks_t[i + 1] not in ENGLISH_STOP_WORDS)
            and f" {toks_t[i]} {toks_t[i + 1]} " in esp
        ))
        sigla = "".join(t[0] for t in toks_t if t)
        tem_sig = len(toks_t) >= 2 and len(sigla) >= 2 and not sigla.isdigit() and sigla not in ENGLISH_STOP_WORDS and sigla in toks_d

        c_pal, c_big, c_sig, c_uni = c_pal + bool(pals), c_big + bool(bigs), c_sig + tem_sig, c_uni + bool(pals or bigs or tem_sig)
        reg = {"query_id": str(rd.query_id), "titulo": tit, "palavras": pals, "bigramas": bigs, "sigla": sigla if tem_sig else None, "texto_antes": str(ra.texto), "texto_depois": str(rd.texto)}
        for chave, cond in (("bigrama", bool(bigs)), ("palavra", bool(pals) and not bigs), ("sigla", tem_sig)):
            if cond and len(exemplos[chave]) < 5:
                exemplos[chave].append(reg)

    taxa = lambda x: (x / n) if n else 0.0
    return {
        "n_afetadas": n, "com_palavra_significativa": c_pal, "taxa_palavra_significativa": taxa(c_pal),
        "com_bigrama_titulo": c_big, "taxa_bigrama_titulo": taxa(c_big),
        "com_sigla_titulo": c_sig, "taxa_sigla_titulo": taxa(c_sig),
        "com_alguma_mencao_parcial": c_uni, "taxa_alguma_mencao_parcial": taxa(c_uni), "exemplos": exemplos,
    }


def _rodar_em_lotes(motor: Buscador, qids: list[str], textos: list[str], k: int, lote: int) -> pd.DataFrame:
    """Executa ``motor`` em lotes para manter o pico de RAM baixo."""
    if not textos:
        return resultados_para_dataframe([], [])
    partes = []
    for i in range(0, len(textos), lote):
        bq, bt = qids[i : i + lote], textos[i : i + lote]
        listas = motor.buscar_lote(bt, k, tamanho_lote=lote) if hasattr(motor, "buscar_lote") else [motor.buscar(t, k) for t in bt]
        partes.append(resultados_para_dataframe(bq, listas))
    df = pd.concat(partes, ignore_index=True)
    validar_dataframe(df, "resultados")
    return df


def conferir_antes(metodo: str, oficial: pd.DataFrame, recalculado: pd.DataFrame, df_calc: pd.DataFrame | None = None, df_of: pd.DataFrame | None = None) -> dict:
    """Confere se os resultados 'antes' reproduzem ``artefatos/resultados/{metodo}_val.parquet``."""
    of = oficial.sort_values(["query_id", "posicao"], kind="mergesort").reset_index(drop=True)
    rec = recalculado.sort_values(["query_id", "posicao"], kind="mergesort").reset_index(drop=True)
    mesmo_tam = len(of) == len(rec)
    ranking_ok = mesmo_tam and (len(of) == 0 or of[["query_id", "posicao", "parent_asin"]].astype(str).equals(rec[["query_id", "posicao", "parent_asin"]].astype(str)))
    max_diff = float(np.abs(of["score"].to_numpy(float) - rec["score"].to_numpy(float)).max()) if (mesmo_tam and len(of)) else (0.0 if mesmo_tam else float("inf"))

    metricas_ok = None
    if df_calc is not None and df_of is not None:
        sub = df_of[(df_of["split"] == "val") & (df_of["metodo"] == metodo) & (df_of["segmento"] == "com_titulo")].set_index(["metrica", "k"])["valor"]
        if not sub.empty:
            calc = df_calc[df_calc["segmento"] == "com_titulo"].set_index(["metrica", "k"])["valor"]
            metricas_ok = all(abs(float(sub.loc[(m, k)]) - float(calc.loc[(m, k)])) <= 1e-9 for m, k in METRICAS)

    return {"metodo": metodo, "n_linhas_oficial": len(of), "n_linhas_recalculado": len(rec), "ranking_identico": bool(ranking_ok), "max_diff_score": max_diff, "scores_compativeis": bool(max_diff <= 1e-5), "metricas_batem_oficial": metricas_ok}


def _series_por_consulta(cons_ord: pd.DataFrame, res: pd.DataFrame, df_met: pd.DataFrame) -> np.ndarray:
    """Matriz ``(n, 4)`` por consulta para o bootstrap pareado, conferida contra ``avaliar_metodo``."""
    if cons_ord.empty:
        return np.zeros((0, len(METRICAS)))
    pos = cons_ord[["query_id", "parent_asin"]].merge(res[["query_id", "parent_asin", "posicao"]], how="left")["posicao"].fillna(0).to_numpy(np.int32)
    pos_f = pos.astype(np.float64)
    cols = []
    for metrica, k in METRICAS:
        ok = (pos > 0) & (pos <= k)
        p = np.where(ok, pos_f, 1.0)
        cols.append(ok.astype(np.float64) if metrica == "recall" else np.where(ok, 1.0 / (np.log2(p + 1.0) if metrica == "ndcg" else p), 0.0))
    mat = np.column_stack(cols)

    idx = df_met.set_index(["segmento", "metrica", "k"])["valor"]
    for seg, mask in (("todos", np.ones(len(cons_ord), bool)), ("com_titulo", cons_ord["cita_titulo"].to_numpy(bool))):
        if np.any(mask):
            for i, (m, k) in enumerate(METRICAS):
                assert abs(float(idx.loc[(seg, m, k)]) - float(mat[mask, i].mean())) < 1e-12
    return mat


def _bootstrap_pareado(a: np.ndarray, b: np.ndarray, n_bootstrap: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Média e IC 95% pareado de ``a - b`` reutilizando ``metricas.bootstrap_ic_matriz``."""
    dif = a - b
    if len(dif) == 0:
        return np.zeros(dif.shape[1]), np.full(dif.shape[1], np.nan), np.full(dif.shape[1], np.nan)
    inf, sup = bootstrap_ic_matriz(dif, n_bootstrap=n_bootstrap, nivel=0.95, seed=seed)
    return dif.mean(axis=0), inf, sup


def _f(v: float) -> float | None:
    return None if pd.isna(v) else float(v)


def executar_sem_cola(*, dir_artefatos: Path | None = None, dir_saida: Path | None = None, metodos=METODOS, tamanho_lote: int = 128, n_bootstrap: int = N_BOOTSTRAP_PADRAO, seed: int = SEED_PADRAO, salvar: bool = True) -> dict:
    """Executa o modo 'sem cola' na validação e grava tudo em ``artefatos/sem_cola/``."""
    art = resolver_dir_artefatos(dir_artefatos)
    saida = Path(dir_saida).expanduser().resolve() if dir_saida else (art / "sem_cola").resolve()
    if saida in (art, art / "resultados"):
        raise ValueError("Saída não pode sobrescrever artefatos/ nem artefatos/resultados/.")

    catalogo = validar_parquet(art / "catalogo.parquet", "catalogo")
    cons_val = validar_parquet(art / "consultas_val.parquet", "consultas")
    pop = validar_parquet(art / "popularidade.parquet", "popularidade")
    res_antes = {m: validar_parquet(art / "resultados" / f"{m}_val.parquet", "resultados") for m in metodos}
    verificar_salvaguarda_sinteticos(art, {"catalogo": catalogo, "consultas_val": cons_val, "popularidade": pop, **res_antes})
    met_of = validar_parquet(art / "metricas.parquet", "metricas") if (art / "metricas.parquet").exists() else None

    # 1. Remove o título das consultas de validação (cita_titulo preservado para marcar o grupo afetado)
    titulos = dict(zip(catalogo["parent_asin"].astype(str), catalogo["titulo"].fillna("").astype(str)))
    cons_sc = cons_val.copy()
    cons_sc["texto"] = [remover_titulo(str(t), titulos[str(a)]) for t, a in zip(cons_val["texto"], cons_val["parent_asin"])]
    validar_dataframe(cons_sc, "consultas")

    mask_af = cons_val["cita_titulo"].to_numpy(bool)
    af_ant, af_dep = cons_val.loc[mask_af].reset_index(drop=True), cons_sc.loc[mask_af].reset_index(drop=True)
    qids_af = af_ant["query_id"].astype(str).tolist()
    qids_set, tams_dep = set(qids_af), af_dep["texto"].astype(str).str.len()
    remocao = {
        "n_total_val": len(cons_val), "n_cita_titulo": int(mask_af.sum()),
        "n_texto_alterado": int((af_ant["texto"].astype(str) != af_dep["texto"].astype(str)).sum()),
        "n_ainda_cita_titulo": sum(consulta_cita_titulo(str(t), titulos[str(a)]) for t, a in zip(af_dep["texto"], af_dep["parent_asin"])),
        "n_vazias": int((af_dep["texto"].astype(str).str.strip() == "").sum()),
        "n_menores_20_chars": int((tams_dep < 20).sum()), "n_menores_50_chars": int((tams_dep < 50).sum()),
        "n_menores_100_chars": int((tams_dep < config.TAMANHO_MIN_CONSULTA).sum()),
        "chars_min_mediana_depois": [int(tams_dep.min()) if len(tams_dep) else 0, float(tams_dep.median()) if len(tams_dep) else 0.0],
    }
    mencoes_parciais = medir_mencoes_parciais(af_ant, af_dep, titulos)

    if salvar:
        (saida / "resultados").mkdir(parents=True, exist_ok=True)
        cons_sc.to_parquet(saida / "consultas_val_sem_cola.parquet", index=False)

    # 2. Roda um motor por vez (conferência do 'antes' + busca 'depois'), liberando RAM
    res_depois, res_recalc = {}, {}
    for m in metodos:
        motor = MOTORES[m](art)
        res_recalc[m] = _rodar_em_lotes(motor, qids_af, af_ant["texto"].astype(str).tolist(), config.TOP_K_PADRAO, tamanho_lote)
        dep_af = _rodar_em_lotes(motor, qids_af, af_dep["texto"].astype(str).tolist(), config.TOP_K_PADRAO, tamanho_lote)
        del motor
        gc.collect()
        mantidos = res_antes[m][~res_antes[m]["query_id"].astype(str).isin(qids_set)]
        res_depois[m] = pd.concat([mantidos, dep_af], ignore_index=True).sort_values(["query_id", "posicao"], kind="mergesort").reset_index(drop=True)
        validar_dataframe(res_depois[m], "resultados")
        if salvar:
            res_depois[m].to_parquet(saida / "resultados" / f"{m}_val_sem_cola.parquet", index=False)

    # 3. Avalia com src/avaliacao/metricas.py + bootstrap pareado
    idx_tfidf, novidade = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo), calcular_novidade_por_item(catalogo, pop)
    cons_ord = cons_val.sort_values("query_id", kind="mergesort").reset_index(drop=True)
    mask_ord = cons_ord["cita_titulo"].to_numpy(bool)
    conferencias, linhas_comp, s_ant, s_dep = {}, [], {}, {}

    for m in metodos:
        m_ant = avaliar_metodo(m, "val", catalogo, cons_val, pop, res_antes[m], ks=(10, 100), n_bootstrap=n_bootstrap, seed=seed, indice_tfidf=idx_tfidf, novidade_por_item=novidade)
        m_dep = avaliar_metodo(m, "val", catalogo, cons_sc, pop, res_depois[m], ks=(10, 100), n_bootstrap=n_bootstrap, seed=seed, indice_tfidf=idx_tfidf, novidade_por_item=novidade)
        conferencias[m] = conferir_antes(m, res_antes[m][res_antes[m]["query_id"].astype(str).isin(qids_set)], res_recalc[m], m_ant, met_of)
        s_ant[m], s_dep[m] = _series_por_consulta(cons_ord, res_antes[m], m_ant), _series_por_consulta(cons_ord, res_depois[m], m_dep)

        ia, id_ = m_ant.set_index(["segmento", "metrica", "k"]), m_dep.set_index(["segmento", "metrica", "k"])
        for grupo, seg, mask, s_off in (("afetadas", "com_titulo", mask_ord, 0), ("todos", "todos", np.ones(len(cons_ord), bool), 100)):
            d_med, d_inf, d_sup = _bootstrap_pareado(s_dep[m][mask], s_ant[m][mask], n_bootstrap, seed + s_off)
            for i, (metrica, k) in enumerate(METRICAS):
                ra, rd = ia.loc[(seg, metrica, k)], id_.loc[(seg, metrica, k)]
                va = float(ra["valor"])
                linhas_comp.append({
                    "grupo": grupo, "metodo": m, "metrica": metrica, "k": k, "n_consultas": int(ra["n_consultas"]),
                    "antes": va, "antes_ic_inf": _f(ra["ic_inf"]), "antes_ic_sup": _f(ra["ic_sup"]),
                    "depois": float(rd["valor"]), "depois_ic_inf": _f(rd["ic_inf"]), "depois_ic_sup": _f(rd["ic_sup"]),
                    "diferenca": float(d_med[i]), "dif_ic_inf": _f(d_inf[i]), "dif_ic_sup": _f(d_sup[i]),
                    "variacao_relativa_pct": (100.0 * float(d_med[i]) / va) if va > 0 else None,
                })

    # 4. Comparação pareada BM25 - TF-IDF no grupo afetado
    linhas_bt = []
    if "bm25" in s_ant and "tfidf" in s_ant:
        ba, ta, bd, td = s_ant["bm25"][mask_ord], s_ant["tfidf"][mask_ord], s_dep["bm25"][mask_ord], s_dep["tfidf"][mask_ord]
        for cond, mb, mt, s_off in (("antes", ba, ta, 200), ("depois", bd, td, 201), ("diferenca_quedas", bd - ba, td - ta, 202)):
            med, inf, sup = _bootstrap_pareado(mb, mt, n_bootstrap, seed + s_off)
            for i, (metrica, k) in enumerate(METRICAS):
                linhas_bt.append({"condicao": cond, "comparacao": "bm25 - tfidf", "metrica": metrica, "k": k, "n_consultas": int(mask_ord.sum()), "bm25": float(mb[:, i].mean()) if len(mb) else 0.0, "tfidf": float(mt[:, i].mean()) if len(mt) else 0.0, "diferenca": float(med[i]), "dif_ic_inf": _f(inf[i]), "dif_ic_sup": _f(sup[i])})

    resumo = {"split": "val", "dir_saida": str(saida), "remocao": remocao, "conferencia_antes": conferencias, "comparacao_metodos": linhas_comp, "comparacao_bm25_tfidf": linhas_bt, "mencoes_parciais": mencoes_parciais}
    if salvar:
        for nome, linhas in (("comparacao_metodos", linhas_comp), ("comparacao_bm25_tfidf", linhas_bt)):
            if linhas:
                df = pd.DataFrame(linhas)
                df.to_parquet(saida / f"{nome}.parquet", index=False)
                df.to_csv(saida / f"{nome}.csv", index=False)
        (saida / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    return resumo


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Modo 'sem cola' na validação (T09).")
    p.add_argument("--artefatos", type=Path, default=None)
    p.add_argument("--saida", type=Path, default=None)
    p.add_argument("--metodos", nargs="+", default=list(METODOS), choices=list(METODOS))
    p.add_argument("--tamanho-lote", type=int, default=128)
    p.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP_PADRAO)
    p.add_argument("--seed", type=int, default=SEED_PADRAO)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    resumo = executar_sem_cola(dir_artefatos=args.artefatos, dir_saida=args.saida, metodos=args.metodos, tamanho_lote=args.tamanho_lote, n_bootstrap=args.n_bootstrap, seed=args.seed)
    if args.json:
        print(json.dumps(resumo, ensure_ascii=False, indent=2))
    else:
        print("Remoção:", resumo["remocao"])
        print("Conferência:", {m: (c["ranking_identico"], c["max_diff_score"]) for m, c in resumo["conferencia_antes"].items()})
        print("\nAntes x depois:\n", pd.DataFrame(resumo["comparacao_metodos"]).round(4).to_string(index=False))
        if resumo["comparacao_bm25_tfidf"]:
            print("\nBM25 - TF-IDF (afetadas):\n", pd.DataFrame(resumo["comparacao_bm25_tfidf"]).round(4).to_string(index=False))
        mp = resumo["mencoes_parciais"]
        print(f"\nMenções parciais (n={mp['n_afetadas']}): palavra={mp['com_palavra_significativa']}, bigrama={mp['com_bigrama_titulo']}, sigla={mp['com_sigla_titulo']}, união={mp['com_alguma_mencao_parcial']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
