"""Rota ``/metricas``: comparação sem reviews × com reviews na validação (T08 parte 1)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from src import config
from src.web.dependencias import contexto_base, obter_estado, templates

logger = logging.getLogger(__name__)
router = APIRouter()

SPLIT_EXIBIDO = "val"

SEGMENTOS_PRINCIPAIS: tuple[str, ...] = ("todos", "item_conhecido", "item_novo")
SEGMENTOS_SECUNDARIOS: tuple[str, ...] = ("com_titulo", "sem_titulo")
TODOS_SEGMENTOS: tuple[str, ...] = SEGMENTOS_PRINCIPAIS + SEGMENTOS_SECUNDARIOS

ROTULOS_SEGMENTO: dict[str, str] = {
    "todos": "Todos",
    "item_conhecido": "Jogos conhecidos",
    "item_novo": "Jogos novos",
    "com_titulo": "Com título",
    "sem_titulo": "Sem título",
}

DESCRICOES_SEGMENTO: dict[str, str] = {
    "todos": "Todas as consultas da validação.",
    "item_conhecido": "Jogos com ao menos uma review no período de treino.",
    "item_novo": "Lançamentos sem nenhuma review no treino (cold-start).",
    "com_titulo": "Consultas cujo texto menciona o título do jogo correto.",
    "sem_titulo": "Consultas que descrevem o jogo sem citar seu título.",
}

# (nome_no_arquivo, k, rotulo_exibido, eh_principal)
METRICAS_RANKING: tuple[tuple[str, int, str, bool], ...] = (
    ("recall", 10, "Recall@10", False),
    ("recall", 100, "Recall@100", True),
    ("ndcg", 10, "NDCG@10", True),
    ("mrr", 10, "MRR@10", False),
)

METRICAS_LISTA: tuple[tuple[str, int, str, str], ...] = (
    ("cobertura", 10, "Cobertura@10", ""),
    ("cobertura", 100, "Cobertura@100", ""),
    ("novidade", 10, "Novidade@10", "bits"),
    ("novidade", 100, "Novidade@100", "bits"),
    ("diversidade", 10, "Diversidade@10", ""),
    ("diversidade", 100, "Diversidade@100", ""),
)

METODOS_COMPARADOS: tuple[str, ...] = ("bm25", "tfidf", "bge", "bge_ft2")
# Métodos que só aparecem quando há dados (sem "aguardando"): o ajustado entrou depois do desenho da página.
METODOS_OPCIONAIS: frozenset[str] = frozenset({"bge_ft2"})


def _metodos_exibidos(celulas_seg: dict[str, dict[tuple[str, int], dict[str, Any]]]) -> tuple[str, ...]:
    def tem(m: str) -> bool:
        return any(c.get("sem") is not None or c.get("com") is not None for c in celulas_seg.get(m, {}).values())
    return tuple(m for m in METODOS_COMPARADOS if m not in METODOS_OPCIONAIS or tem(m))
METODO_REFERENCIA = "popularidade"

# Nos gráficos a cor indica a versão do texto; o método é identificado no eixo
COR_SEM_REVIEWS = "#aab7c4"
COR_COM_REVIEWS = "#e47911"

INFO_METODO: dict[str, dict[str, str]] = {
    "bm25": {"rotulo": "BM25", "tipo": "Léxico", "cor": "#d95926", "cor_clara": "#f5cbb8"},
    "tfidf": {"rotulo": "TF-IDF", "tipo": "Léxico", "cor": "#3987e5", "cor_clara": "#c2dcf8"},
    "bge": {"rotulo": "BGE-M3 base", "tipo": "Neural denso, sem ajuste", "cor": "#7a8a99", "cor_clara": "#d5dde4"},
    "bge_ft2": {"rotulo": "BGE-M3 ajustado", "tipo": "Neural denso, ajustado (F2)", "cor": "#199e70", "cor_clara": "#b5e6d4"},
    "popularidade": {
        "rotulo": "Popularidade",
        "tipo": "Baseline sem texto",
        "cor": "#b87a00",
        "cor_clara": "#f4dfa8",
    },
}

EXPLICACOES_METRICAS: tuple[tuple[str, str], ...] = (
    (
        "Recall@10 e Recall@100 (= HitRate@K)",
        "Proporção de consultas em que o único jogo relevante aparece no top K. Como há 1 jogo relevante por consulta, Recall@K = HitRate@K.",
    ),
    (
        "NDCG@10",
        "Nota de ordenação no top 10 que vale 1/log₂(posição + 1) quando o jogo aparece e 0 fora dele; premia acertar mais perto do topo.",
    ),
    (
        "MRR@10",
        "Média de 1/posição do jogo relevante no top 10 (0 fora dele); cai mais rápido que o NDCG quando o acerto desce no ranking.",
    ),
    (
        "Cobertura@K",
        "Fração do catálogo que aparece em ao menos uma lista retornada (0 a 1); não mede acerto.",
    ),
    (
        "Novidade@K (bits)",
        "Média de −log₂ da popularidade suavizada no treino; valores maiores indicam jogos menos populares (cauda longa).",
    ),
    (
        "Diversidade@K",
        "Média de 1 − similaridade de cosseno (TF-IDF do catálogo original) entre pares da lista (0 a 1).",
    ),
)


# ---------------------------------------------------------------------------
# Formatação brasileira (vírgula decimal, ponto de milhar, sinal explícito)
# ---------------------------------------------------------------------------

def _numero_valido(valor: Any) -> float | None:
    if valor is None:
        return None
    try:
        num = float(valor)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def fmt_int(valor: Any) -> str:
    """Formata inteiro com separador de milhar por ponto (ex.: ``14.595``)."""
    num = _numero_valido(valor)
    if num is None:
        return "—"
    return f"{int(round(num)):,}".replace(",", ".")


def fmt_num(valor: Any, casas: int = 4) -> str:
    """Formata decimal com vírgula brasileira (ex.: ``0,4490``)."""
    num = _numero_valido(valor)
    if num is None:
        return "—"
    if abs(num) < 10 ** (-(casas + 2)):
        num = 0.0
    texto = f"{abs(num):,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"−{texto}" if num < 0 else texto


def fmt_delta(valor: Any, casas: int = 4) -> str:
    """Formata diferença sempre com sinal explícito ``+`` ou ``−``."""
    num = _numero_valido(valor)
    if num is None:
        return "—"
    if abs(num) < 10 ** (-(casas + 2)):
        return "0," + "0" * casas if casas > 0 else "0"
    texto = f"{abs(num):,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"+{texto}" if num > 0 else f"−{texto}"


def fmt_pct(valor: Any, casas: int = 1, com_sinal: bool = True) -> str:
    """Formata percentual com vírgula (ex.: ``+17,9%`` ou ``78,7%``)."""
    num = _numero_valido(valor)
    if num is None:
        return ""
    if com_sinal:
        return f"{fmt_delta(num, casas)}%"
    return f"{fmt_num(num, casas)}%"


def fmt_ic(ic_inf: Any, ic_sup: Any, casas: int = 4, com_sinal: bool = False) -> str:
    """Formata intervalo de confiança de 95% no padrão ``[inf; sup]``."""
    inf = _numero_valido(ic_inf)
    sup = _numero_valido(ic_sup)
    if inf is None or sup is None:
        return ""
    fn = fmt_delta if com_sinal else fmt_num
    return f"[{fn(inf, casas)}; {fn(sup, casas)}]"


# ---------------------------------------------------------------------------
# Leitura somente leitura dos artefatos de validação
# ---------------------------------------------------------------------------

def _ler_parquet_seguro(caminho: Path) -> pd.DataFrame | None:
    if not caminho.exists():
        return None
    try:
        return pd.read_parquet(caminho)
    except Exception:
        logger.warning("Não foi possível ler %s.", caminho, exc_info=True)
        return None


def _ler_resumo_seguro(caminho: Path) -> dict[str, Any] | None:
    if not caminho.exists():
        return None
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Não foi possível ler %s.", caminho, exc_info=True)
        return None
    if not isinstance(dados, dict):
        return None
    # Ignora se o resumo pertencer a outro split que não validação.
    split_resumo = dados.get("split")
    if split_resumo is not None and str(split_resumo).strip() != SPLIT_EXIBIDO:
        return None
    return dados


def _filtrar_split_val(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    if "split" in df.columns:
        df = df[df["split"].astype(str) == SPLIT_EXIBIDO].copy()
        if df.empty:
            return None
    return df


def _classificar_diferenca(
    dif: float | None,
    dif_ic_inf: float | None,
    dif_ic_sup: float | None,
    *,
    pareada: bool,
) -> dict[str, Any]:
    """Classifica a diferença com rótulo textual acessível e checagem de IC com zero."""
    if dif is None:
        return {
            "classe": "ausente",
            "rotulo": "",
            "ic_inclui_zero": False,
            "sem_ic_pareado": False,
        }

    tem_ic = pareada and dif_ic_inf is not None and dif_ic_sup is not None
    if tem_ic:
        assert dif_ic_inf is not None and dif_ic_sup is not None
        inclui_zero = dif_ic_inf <= 0.0 <= dif_ic_sup
        if inclui_zero:
            return {
                "classe": "neutro",
                "rotulo": "IC inclui zero",
                "ic_inclui_zero": True,
                "sem_ic_pareado": False,
            }
        if dif > 0:
            return {
                "classe": "ganho",
                "rotulo": "Ganho",
                "ic_inclui_zero": False,
                "sem_ic_pareado": False,
            }
        if dif < 0:
            return {
                "classe": "queda",
                "rotulo": "Queda",
                "ic_inclui_zero": False,
                "sem_ic_pareado": False,
            }
        return {
            "classe": "neutro",
            "rotulo": "Sem mudança",
            "ic_inclui_zero": True,
            "sem_ic_pareado": False,
        }

    # Sem arquivo pareado (ex.: BGE vindo só de metricas.parquet): nunca inventar IC.
    if dif > 0:
        rotulo = "Maior (sem IC pareado)"
        classe = "ganho"
    elif dif < 0:
        rotulo = "Menor (sem IC pareado)"
        classe = "queda"
    else:
        rotulo = "Sem mudança (sem IC pareado)"
        classe = "neutro"
    return {
        "classe": classe,
        "rotulo": rotulo,
        "ic_inclui_zero": False,
        "sem_ic_pareado": True,
    }


def carregar_dados_metricas(dir_artefatos: Path | None = None) -> dict[str, Any]:
    """Carrega ``comparacao.parquet``, ``resumo.json`` e ``metricas.parquet`` (só validação)."""
    raiz = Path(dir_artefatos) if dir_artefatos is not None else config.ARTEFATOS
    dir_rev = raiz / "com_reviews_uteis"

    df_base_bruto = _ler_parquet_seguro(raiz / "metricas.parquet")
    df_base = _filtrar_split_val(df_base_bruto)

    resumo = _ler_resumo_seguro(dir_rev / "resumo.json")
    df_comp_bruto = _ler_parquet_seguro(dir_rev / "comparacao.parquet")
    # neural (bge, bge_ft2): mesmo formato, gerado por src.avaliacao.comparacao_neural
    df_neural = _ler_parquet_seguro(dir_rev / "comparacao_neural.parquet")
    if df_neural is not None and not df_neural.empty:
        df_comp_bruto = df_neural if df_comp_bruto is None else pd.concat([df_comp_bruto, df_neural], ignore_index=True)
    # Se resumo existir com split != val (já descartado acima), verifica o arquivo bruto:
    resumo_outro_split = False
    caminho_resumo = dir_rev / "resumo.json"
    if caminho_resumo.exists() and resumo is None:
        try:
            bruto = json.loads(caminho_resumo.read_text(encoding="utf-8"))
            if isinstance(bruto, dict) and bruto.get("split") not in (None, SPLIT_EXIBIDO):
                resumo_outro_split = True
        except Exception:
            pass

    df_comp = None if resumo_outro_split else _filtrar_split_val(df_comp_bruto)

    # Indexa metricas.parquet por (metodo, segmento, metrica, k)
    indice_base: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    n_consultas: dict[str, int] = {}
    if df_base is not None:
        for row in df_base.itertuples(index=False):
            metodo = str(row.metodo)
            seg = str(row.segmento)
            met = str(row.metrica)
            k = int(row.k)
            n_c = int(row.n_consultas) if _numero_valido(row.n_consultas) is not None else 0
            if n_c > 0 and seg not in n_consultas:
                n_consultas[seg] = n_c
            indice_base[(metodo, seg, met, k)] = {
                "valor": _numero_valido(row.valor),
                "ic_inf": _numero_valido(row.ic_inf),
                "ic_sup": _numero_valido(row.ic_sup),
                "n_consultas": n_c,
            }

    # Indexa comparacao.parquet por (metodo, segmento, metrica, k)
    indice_comp: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    if df_comp is not None:
        for row in df_comp.itertuples(index=False):
            metodo = str(row.metodo)
            seg = str(row.segmento)
            met = str(row.metrica)
            k = int(row.k)
            n_c = int(row.n_consultas) if _numero_valido(row.n_consultas) is not None else 0
            if n_c > 0:
                n_consultas[seg] = n_c
            indice_comp[(metodo, seg, met, k)] = {
                "sem": _numero_valido(row.sem_reviews),
                "sem_ic_inf": _numero_valido(row.sem_ic_inf),
                "sem_ic_sup": _numero_valido(row.sem_ic_sup),
                "com": _numero_valido(row.com_reviews),
                "com_ic_inf": _numero_valido(row.com_ic_inf),
                "com_ic_sup": _numero_valido(row.com_ic_sup),
                "dif": _numero_valido(row.diferenca),
                "dif_ic_inf": _numero_valido(row.dif_ic_inf),
                "dif_ic_sup": _numero_valido(row.dif_ic_sup),
                "var_rel_pct": _numero_valido(getattr(row, "variacao_relativa_pct", None)),
                "n_consultas": n_c,
            }

    # Monta grade consolidada de ranking por segmento e método
    ranking: dict[str, dict[str, dict[tuple[str, int], dict[str, Any]]]] = {}
    segmentos_presentes = [
        s for s in TODOS_SEGMENTOS
        if s in n_consultas
        or any(k[1] == s for k in indice_comp)
        or any(k[1] == s for k in indice_base)
    ]

    for seg in TODOS_SEGMENTOS:
        ranking[seg] = {}
        for metodo in (*METODOS_COMPARADOS, METODO_REFERENCIA):
            celulas: dict[tuple[str, int], dict[str, Any]] = {}
            for met, k, _rotulo, _princ in METRICAS_RANKING:
                chave_comp = (metodo, seg, met, k)
                if metodo != METODO_REFERENCIA and chave_comp in indice_comp:
                    reg = indice_comp[chave_comp]
                    cls = _classificar_diferenca(
                        reg["dif"], reg["dif_ic_inf"], reg["dif_ic_sup"], pareada=True
                    )
                    celulas[(met, k)] = {
                        "sem": reg["sem"],
                        "sem_ic_inf": reg["sem_ic_inf"],
                        "sem_ic_sup": reg["sem_ic_sup"],
                        "com": reg["com"],
                        "com_ic_inf": reg["com_ic_inf"],
                        "com_ic_sup": reg["com_ic_sup"],
                        "dif": reg["dif"],
                        "dif_ic_inf": reg["dif_ic_inf"],
                        "dif_ic_sup": reg["dif_ic_sup"],
                        "var_rel_pct": reg["var_rel_pct"],
                        "pareada": True,
                        **cls,
                    }
                    continue

                base_sem = indice_base.get((metodo, seg, met, k))
                base_com = (
                    indice_base.get((f"{metodo}_reviews", seg, met, k))
                    if metodo != METODO_REFERENCIA
                    else None
                )
                sem_v = base_sem["valor"] if base_sem else None
                com_v = base_com["valor"] if base_com else None
                dif_v = (com_v - sem_v) if (sem_v is not None and com_v is not None) else None
                var_rel = (
                    (dif_v / sem_v * 100.0)
                    if (dif_v is not None and sem_v is not None and sem_v > 0)
                    else None
                )
                cls = _classificar_diferenca(dif_v, None, None, pareada=False)
                celulas[(met, k)] = {
                    "sem": sem_v,
                    "sem_ic_inf": base_sem["ic_inf"] if base_sem else None,
                    "sem_ic_sup": base_sem["ic_sup"] if base_sem else None,
                    "com": com_v,
                    "com_ic_inf": base_com["ic_inf"] if base_com else None,
                    "com_ic_sup": base_com["ic_sup"] if base_com else None,
                    "dif": dif_v,
                    "dif_ic_inf": None,
                    "dif_ic_sup": None,
                    "var_rel_pct": var_rel,
                    "pareada": False,
                    **cls,
                }
            ranking[seg][metodo] = celulas

    # Qualidade da lista (segmento = todos)
    qualidade_lista = _montar_qualidade_lista(resumo, indice_base)
    desempenho = _montar_desempenho(resumo)

    geracao = (resumo or {}).get("geracao") or {}
    parametros_rev = geracao.get("parametros") if isinstance(geracao, dict) else None
    jogos_rev = geracao.get("jogos") if isinstance(geracao, dict) else None

    tem_comparacao = bool(indice_comp)
    tem_base = bool(indice_base)
    return {
        "tem_algum_dado": tem_comparacao or tem_base,
        "tem_comparacao": tem_comparacao,
        "tem_base": tem_base,
        "tem_resumo": resumo is not None,
        "n_consultas": n_consultas,
        "segmentos_presentes": segmentos_presentes,
        "ranking": ranking,
        "qualidade_lista": qualidade_lista,
        "desempenho": desempenho,
        "parametros_reviews": parametros_rev if isinstance(parametros_rev, dict) else None,
        "jogos_reviews": jogos_rev if isinstance(jogos_rev, dict) else None,
        "n_bootstrap": (resumo or {}).get("n_bootstrap"),
        "procedimento_latencia": (resumo or {}).get("procedimento_latencia"),
    }


def _montar_qualidade_lista(
    resumo: dict[str, Any] | None,
    indice_base: dict[tuple[str, str, str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Monta tabela discreta de qualidade da lista (cobertura, novidade, diversidade) em ``todos``."""
    por_chave: dict[tuple[str, str, int], dict[str, float | None]] = {}
    if resumo and isinstance(resumo.get("metricas_lista"), list):
        for item in resumo["metricas_lista"]:
            if str(item.get("segmento", "todos")) != "todos":
                continue
            met = str(item.get("metrica", ""))
            k = int(item.get("k", 0))
            metodo = str(item.get("metodo", ""))
            por_chave[(metodo, met, k)] = {
                "sem": _numero_valido(item.get("sem_reviews")),
                "com": _numero_valido(item.get("com_reviews")),
                "dif": _numero_valido(item.get("diferenca")),
            }

    # Complementa com metricas.parquet (fallback sem resumo.json, popularidade e BGE futuro)
    for metodo in (*METODOS_COMPARADOS, METODO_REFERENCIA):
        for met, k, _rotulo, _unid in METRICAS_LISTA:
            if (metodo, met, k) in por_chave:
                continue
            base_sem = indice_base.get((metodo, "todos", met, k))
            base_com = (
                indice_base.get((f"{metodo}_reviews", "todos", met, k))
                if metodo != METODO_REFERENCIA
                else None
            )
            sem_v = base_sem["valor"] if base_sem else None
            com_v = base_com["valor"] if base_com else None
            if sem_v is None and com_v is None:
                continue
            dif_v = (com_v - sem_v) if (sem_v is not None and com_v is not None) else None
            por_chave[(metodo, met, k)] = {"sem": sem_v, "com": com_v, "dif": dif_v}

    blocos: list[dict[str, Any]] = []
    for metodo in (*METODOS_COMPARADOS, METODO_REFERENCIA):
        linhas_met: list[dict[str, Any]] = []
        for met, k, rotulo, unidade in METRICAS_LISTA:
            reg = por_chave.get((metodo, met, k))
            if reg is None:
                continue
            casas = 2 if met == "novidade" else 4
            linhas_met.append(
                {
                    "metrica": met,
                    "k": k,
                    "rotulo": rotulo,
                    "unidade": unidade,
                    "sem_fmt": fmt_num(reg["sem"], casas),
                    "com_fmt": fmt_num(reg["com"], casas) if reg["com"] is not None else "—",
                    "dif": reg["dif"],
                    "dif_fmt": fmt_delta(reg["dif"], casas) if reg["dif"] is not None else "—",
                }
            )
        if linhas_met:
            info = INFO_METODO[metodo]
            blocos.append(
                {
                    "metodo": metodo,
                    "rotulo": info["rotulo"],
                    "tipo": info["tipo"],
                    "cor": info["cor"],
                    "eh_referencia": metodo == METODO_REFERENCIA,
                    "linhas": linhas_met,
                }
            )
    return blocos


def _montar_desempenho(resumo: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extrai tempo de construção do índice e latência (média, p50, p95) de ``resumo.json``."""
    if not resumo or not isinstance(resumo.get("desempenho"), dict):
        return []
    desempenho_raw = resumo["desempenho"]
    linhas: list[dict[str, Any]] = []
    ordem = [m for m in METODOS_COMPARADOS if m in desempenho_raw]
    for extras in sorted(desempenho_raw):
        if extras not in ordem:
            ordem.append(extras)

    for metodo in ordem:
        bloco = desempenho_raw.get(metodo)
        if not isinstance(bloco, dict):
            continue
        sem = bloco.get("sem_reviews") or {}
        com = bloco.get("com_reviews") or {}
        sem_am = sem.get("amostra_unitaria") or {}
        com_am = com.get("amostra_unitaria") or {}

        c_sem = _numero_valido(sem.get("tempo_construcao_s"))
        c_com = _numero_valido(com.get("tempo_construcao_s"))
        c_razao = (c_com / c_sem) if (c_sem and c_com is not None and c_sem > 0) else None

        m_sem = _numero_valido(sem_am.get("latencia_media_ms"))
        m_com = _numero_valido(com_am.get("latencia_media_ms"))
        m_pct = ((m_com - m_sem) / m_sem * 100.0) if (m_sem and m_com is not None and m_sem > 0) else None

        p95_sem = _numero_valido(sem_am.get("latencia_p95_ms"))
        p95_com = _numero_valido(com_am.get("latencia_p95_ms"))
        p95_pct = (
            ((p95_com - p95_sem) / p95_sem * 100.0)
            if (p95_sem and p95_com is not None and p95_sem > 0)
            else None
        )

        info = INFO_METODO.get(metodo, {"rotulo": metodo.upper(), "tipo": "", "cor": "#565959"})
        linhas.append(
            {
                "metodo": metodo,
                "rotulo": info["rotulo"],
                "cor": info["cor"],
                "construcao_sem": fmt_num(c_sem, 2),
                "construcao_com": fmt_num(c_com, 2),
                "construcao_fator": f"{fmt_num(c_razao, 2)}×" if c_razao is not None else "—",
                "media_sem": fmt_num(m_sem, 2),
                "media_com": fmt_num(m_com, 2),
                "media_var": fmt_pct(m_pct, 0) if m_pct is not None else "—",
                "p95_sem": fmt_num(p95_sem, 2),
                "p95_com": fmt_num(p95_com, 2),
                "p95_var": fmt_pct(p95_pct, 0) if p95_pct is not None else "—",
                "n_amostra": sem_am.get("n_consultas") or com_am.get("n_consultas"),
            }
        )
    return linhas


# ---------------------------------------------------------------------------
# Resposta curta derivada dos dados + gráficos SVG (eixo começando em zero)
# ---------------------------------------------------------------------------

def _direcao_segmento(celulas_metodos: dict[str, dict[tuple[str, int], dict[str, Any]]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Avalia direção agregada em Recall@100 e NDCG@10 para métodos com comparação sem×com."""
    resumos_metodos: list[dict[str, Any]] = []
    sinais: list[str] = []

    for metodo in METODOS_COMPARADOS:
        cel_r100 = celulas_metodos.get(metodo, {}).get(("recall", 100), {})
        cel_ndcg = celulas_metodos.get(metodo, {}).get(("ndcg", 10), {})
        tem_r100 = cel_r100.get("sem") is not None and cel_r100.get("com") is not None
        tem_ndcg = cel_ndcg.get("sem") is not None and cel_ndcg.get("com") is not None
        if not (tem_r100 or tem_ndcg):
            continue

        for cel in (cel_r100, cel_ndcg):
            if cel.get("dif") is None:
                continue
            if cel.get("ic_inclui_zero"):
                sinais.append("neutro")
            elif cel["dif"] > 0:
                sinais.append("ganho")
            elif cel["dif"] < 0:
                sinais.append("queda")
            else:
                sinais.append("neutro")

        info = INFO_METODO[metodo]
        resumos_metodos.append(
            {
                "metodo": metodo,
                "rotulo": info["rotulo"],
                "cor": info["cor"],
                "r100_sem": fmt_num(cel_r100.get("sem"), 4) if tem_r100 else None,
                "r100_com": fmt_num(cel_r100.get("com"), 4) if tem_r100 else None,
                "r100_dif": fmt_delta(cel_r100.get("dif"), 4) if tem_r100 else None,
                "r100_pct": fmt_pct(cel_r100.get("var_rel_pct"), 1) if tem_r100 else "",
                "r100_classe": cel_r100.get("classe", "neutro"),
                "ndcg_sem": fmt_num(cel_ndcg.get("sem"), 4) if tem_ndcg else None,
                "ndcg_com": fmt_num(cel_ndcg.get("com"), 4) if tem_ndcg else None,
                "ndcg_dif": fmt_delta(cel_ndcg.get("dif"), 4) if tem_ndcg else None,
                "ndcg_pct": fmt_pct(cel_ndcg.get("var_rel_pct"), 1) if tem_ndcg else "",
                "ndcg_classe": cel_ndcg.get("classe", "neutro"),
            }
        )

    if not sinais:
        return None, []
    if all(s == "ganho" for s in sinais):
        return "ganho", resumos_metodos
    if all(s == "queda" for s in sinais):
        return "queda", resumos_metodos
    return "misto", resumos_metodos


def _montar_veredito(dados: dict[str, Any]) -> dict[str, Any] | None:
    """Deriva a resposta curta do topo exclusivamente a partir dos dados carregados."""
    ranking = dados["ranking"]
    n_consultas = dados["n_consultas"]

    dir_geral, res_geral = _direcao_segmento(ranking["todos"])
    dir_conh, res_conh = _direcao_segmento(ranking["item_conhecido"])
    dir_novo, res_novo = _direcao_segmento(ranking["item_novo"])

    if dir_geral is None and dir_conh is None and dir_novo is None:
        return None

    # Frase-síntese reativa aos três cenários
    if dir_geral == "ganho":
        if dir_conh == "ganho" and dir_novo == "queda":
            manchete = "Sim, no geral — com forte ganho em jogos conhecidos, mas queda nos jogos novos."
        elif dir_conh == "ganho" and dir_novo == "ganho":
            manchete = "Sim — melhora o resultado geral, tanto em jogos conhecidos quanto em jogos novos."
        elif dir_conh == "ganho" and dir_novo == "misto":
            manchete = "Sim, no geral — melhora os jogos conhecidos, com efeito misto ou inconclusivo nos jogos novos."
        else:
            manchete = "Sim, no geral — acrescentar reviews melhora os métodos avaliados na validação."
    elif dir_geral == "queda":
        if dir_conh == "ganho":
            manchete = "Não no geral — apesar de ajudar jogos conhecidos, o saldo geral cai na validação."
        else:
            manchete = "Não — acrescentar reviews reduz o desempenho geral dos métodos avaliados na validação."
    elif dir_geral == "misto":
        manchete = "Resultado misto ou inconclusivo no geral — confira cada método e se o IC 95% inclui zero."
    else:
        manchete = "Comparação parcial disponível — veja o recorte por segmento abaixo."

    rotulo_status = {
        "ganho": "Melhora com reviews",
        "queda": "Piora com reviews",
        "misto": "Efeito misto / IC inclui 0",
    }

    cartoes: list[dict[str, Any]] = []
    for seg_id, titulo, direcao, lista_met in (
        ("todos", "No geral", dir_geral, res_geral),
        ("item_conhecido", "Jogos conhecidos", dir_conh, res_conh),
        ("item_novo", "Jogos novos", dir_novo, res_novo),
    ):
        if direcao is None:
            continue
        cartoes.append(
            {
                "segmento": seg_id,
                "titulo": titulo,
                "n_consultas_fmt": fmt_int(n_consultas.get(seg_id)),
                "classe": direcao,
                "status_rotulo": rotulo_status[direcao],
                "metodos": lista_met,
            }
        )

    return {
        "manchete": manchete,
        "cartoes": cartoes,
        "cold_start": _montar_cold_start(dados, dir_novo, res_novo),
    }


def _montar_cold_start(
    dados: dict[str, Any], direcao: str | None, metodos: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Números do aviso sobre jogos novos (``None`` sem comparação nesse segmento)."""
    if direcao is None:
        return None
    n_novos = dados["n_consultas"].get("item_novo")
    n_total = dados["n_consultas"].get("todos")
    pop = dados["ranking"]["item_novo"].get(METODO_REFERENCIA, {}).get(("recall", 100), {})
    return {
        "direcao": direcao,
        "n_novos_fmt": fmt_int(n_novos),
        "n_total_fmt": fmt_int(n_total),
        "pct_fmt": fmt_pct(100.0 * n_novos / n_total, 1, com_sinal=False) if n_novos and n_total else "",
        "metodos": metodos,
        "pop_r100": fmt_num(pop.get("sem"), 4) if pop.get("sem") is not None else None,
    }


def _teto_eixo_limpo(valor_max: float) -> tuple[float, list[float]]:
    """Calcula teto limpo acima de ``valor_max`` com eixo começando sempre em zero."""
    if valor_max <= 0:
        return 0.5, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    alvo = valor_max * 1.18
    for passo in (0.02, 0.05, 0.1, 0.2, 0.25):
        n_passos = math.ceil(alvo / passo)
        teto = round(n_passos * passo, 4)
        if 4 <= n_passos <= 6 and teto >= alvo:
            ticks = [round(i * passo, 4) for i in range(n_passos + 1)]
            return teto, ticks
    teto = min(1.0, math.ceil(alvo * 10) / 10)
    if teto < alvo:
        teto = round(alvo, 2)
    passo = teto / 5.0
    ticks = [round(i * passo, 4) for i in range(6)]
    return teto, ticks


def _montar_grafico_svg(
    celulas_seg: dict[str, dict[tuple[str, int], dict[str, Any]]],
    metrica: str,
    k: int,
    titulo: str,
    subtitulo: str,
) -> dict[str, Any]:
    """Calcula coordenadas prontas para um gráfico de barras SVG (eixo em 0 + popularidade)."""
    largura = 560
    altura = 276
    ml, mr, mt, mb = 48, 86, 26, 60
    plot_w = largura - ml - mr
    plot_h = altura - mt - mb
    y_base = mt + plot_h

    valores: list[float] = []
    for metodo in METODOS_COMPARADOS:
        cel = celulas_seg.get(metodo, {}).get((metrica, k), {})
        if cel.get("sem") is not None:
            valores.append(float(cel["sem"]))
        if cel.get("com") is not None:
            valores.append(float(cel["com"]))

    pop_cel = celulas_seg.get(METODO_REFERENCIA, {}).get((metrica, k), {})
    pop_val = pop_cel.get("sem")
    if pop_val is not None:
        valores.append(float(pop_val))

    y_max, ticks_val = _teto_eixo_limpo(max(valores) if valores else 0.0)

    def map_y(v: float) -> float:
        return round(y_base - (max(0.0, v) / y_max) * plot_h, 2)

    ticks = [
        {"valor": t, "rotulo": fmt_num(t, 2), "y": map_y(t)}
        for t in ticks_val
    ]

    grupos: list[dict[str, Any]] = []
    exibidos = _metodos_exibidos(celulas_seg)
    n_grupos = len(exibidos)
    slot_w = plot_w / n_grupos
    bar_w = 42.0
    gap = 10.0

    for idx, metodo in enumerate(exibidos):
        info = INFO_METODO[metodo]
        cel = celulas_seg.get(metodo, {}).get((metrica, k), {})
        sem_v = cel.get("sem")
        com_v = cel.get("com")
        centro_x = ml + slot_w * (idx + 0.5)

        if sem_v is None and com_v is None:
            grupos.append(
                {
                    "metodo": metodo,
                    "rotulo": info["rotulo"],
                    "aguardando": True,
                    "centro_x": round(centro_x, 2),
                    "caixa_x": round(centro_x - 46, 2),
                    "caixa_y": round(y_base - 44, 2),
                    "caixa_w": 92,
                    "caixa_h": 36,
                    "texto_y": round(y_base - 22, 2),
                    "barras": [],
                }
            )
            continue

        barras: list[dict[str, Any]] = []
        if sem_v is not None and com_v is not None:
            pares = [
                ("Sem reviews", float(sem_v), COR_SEM_REVIEWS, centro_x - gap / 2 - bar_w),
                ("Com reviews", float(com_v), COR_COM_REVIEWS, centro_x + gap / 2),
            ]
        elif sem_v is not None:
            pares = [("Sem reviews", float(sem_v), COR_SEM_REVIEWS, centro_x - bar_w / 2)]
        else:
            pares = [("Com reviews", float(com_v), COR_COM_REVIEWS, centro_x - bar_w / 2)]

        for tipo_barra, val, preenchimento, bx in pares:
            by = map_y(val)
            bh = max(1.5, round(y_base - by, 2))
            barras.append(
                {
                    "tipo": tipo_barra,
                    "curto": "sem" if tipo_barra == "Sem reviews" else "com",
                    "valor_fmt": fmt_num(val, 3),
                    "valor_completo": fmt_num(val, 4),
                    "x": round(bx, 2),
                    "y": by,
                    "w": bar_w,
                    "h": bh,
                    "label_x": round(bx + bar_w / 2, 2),
                    "label_y": round(max(mt + 10, by - 6), 2),
                    "fill": preenchimento,
                }
            )

        grupos.append(
            {
                "metodo": metodo,
                "rotulo": info["rotulo"],
                "aguardando": False,
                "centro_x": round(centro_x, 2),
                "barras": barras,
            }
        )

    linha_pop = None
    if pop_val is not None:
        yp = map_y(float(pop_val))
        # Posiciona o rótulo na margem direita, alinhado à linha tracejada sem colidir com barras
        rotulo_y = round(min(y_base - 2, max(mt + 12, yp + 4)), 2)
        linha_pop = {
            "y": yp,
            "rotulo_y": rotulo_y,
            "valor_fmt": fmt_num(pop_val, 4),
            "rotulo_curto": f"Pop. {fmt_num(pop_val, 3)}",
            "texto": f"Popularidade: {fmt_num(pop_val, 4)}",
        }

    # Descrição acessível para leitores de tela
    partes_alt = []
    for g in grupos:
        if g["aguardando"]:
            partes_alt.append(f"{g['rotulo']}: aguardando resultados")
        else:
            vals = ", ".join(f"{b['tipo']} {b['valor_completo']}" for b in g["barras"])
            partes_alt.append(f"{g['rotulo']} ({vals})")
    if linha_pop:
        partes_alt.append(linha_pop["texto"])

    return {
        "titulo": titulo,
        "subtitulo": subtitulo,
        "largura": largura,
        "altura": altura,
        "ml": ml,
        "mr": mr,
        "mt": mt,
        "y_base": y_base,
        "x_fim": largura - mr,
        "ticks": ticks,
        "grupos": grupos,
        "popularidade": linha_pop,
        "descricao_acessivel": f"Gráfico de barras de {titulo} com eixo começando em zero. " + "; ".join(partes_alt) + ".",
    }


def _montar_linhas_tabela(
    celulas_seg: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Monta os blocos de linhas da tabela lado a lado para o segmento ativo."""
    blocos: list[dict[str, Any]] = []
    for metodo in (*_metodos_exibidos(celulas_seg), METODO_REFERENCIA):
        cel_m = celulas_seg.get(metodo, {})
        eh_ref = metodo == METODO_REFERENCIA
        tem_algum_valor = any(
            c.get("sem") is not None or c.get("com") is not None
            for c in cel_m.values()
        )
        # Popularidade só entra se existir nos dados; BGE entra sempre (aguardando quando ausente).
        if eh_ref and not tem_algum_valor:
            continue

        info = INFO_METODO[metodo]
        aguardando = (not eh_ref) and (not tem_algum_valor)
        linhas: list[dict[str, Any]] = []
        if not aguardando:
            for met, k, rotulo_met, eh_principal in METRICAS_RANKING:
                c = cel_m.get((met, k), {})
                linhas.append(
                    {
                        "metrica": met,
                        "k": k,
                        "rotulo": rotulo_met,
                        "principal": eh_principal,
                        "sem_fmt": fmt_num(c.get("sem"), 4),
                        "sem_ic": fmt_ic(c.get("sem_ic_inf"), c.get("sem_ic_sup"), 4),
                        "com_fmt": fmt_num(c.get("com"), 4) if c.get("com") is not None else (
                            "—" if eh_ref else "indisponível"
                        ),
                        "com_ic": fmt_ic(c.get("com_ic_inf"), c.get("com_ic_sup"), 4),
                        "com_ausente": c.get("com") is None,
                        "dif_fmt": fmt_delta(c.get("dif"), 4) if c.get("dif") is not None else "—",
                        "dif_ic": fmt_ic(c.get("dif_ic_inf"), c.get("dif_ic_sup"), 4, com_sinal=True),
                        "var_rel_fmt": fmt_pct(c.get("var_rel_pct"), 1) if c.get("var_rel_pct") is not None else "",
                        "classe": c.get("classe", "ausente"),
                        "rotulo_dif": c.get("rotulo", ""),
                        "ic_inclui_zero": bool(c.get("ic_inclui_zero")),
                        "sem_ic_pareado": bool(c.get("sem_ic_pareado")),
                        "pareada": bool(c.get("pareada")),
                    }
                )

        blocos.append(
            {
                "metodo": metodo,
                "rotulo": info["rotulo"],
                "tipo": info["tipo"],
                "cor": info["cor"],
                "eh_referencia": eh_ref,
                "aguardando": aguardando,
                "linhas": linhas,
            }
        )
    return blocos


# ---------------------------------------------------------------------------
# Rota FastAPI
# ---------------------------------------------------------------------------

@router.get("/metricas", response_class=HTMLResponse)
def pagina_metricas(
    request: Request,
    segmento: str = Query(default="todos", max_length=40),
) -> HTMLResponse:
    """Exibe a comparação sem reviews × com reviews na validação por segmento."""
    estado = obter_estado(request)
    dados = carregar_dados_metricas(estado.dir_artefatos)

    seg_pedido = segmento.strip().lower()
    if seg_pedido in dados["segmentos_presentes"]:
        seg_ativo = seg_pedido
    elif "todos" in dados["segmentos_presentes"]:
        seg_ativo = "todos"
    elif dados["segmentos_presentes"]:
        seg_ativo = dados["segmentos_presentes"][0]
    else:
        seg_ativo = "todos"

    celulas_seg = dados["ranking"].get(seg_ativo, {})
    veredito = _montar_veredito(dados) if dados["tem_algum_dado"] else None
    blocos_tabela = _montar_linhas_tabela(celulas_seg) if dados["tem_algum_dado"] else []

    graficos: list[dict[str, Any]] = []
    if dados["tem_algum_dado"]:
        graficos = [
            _montar_grafico_svg(
                celulas_seg, "recall", 100, "Recall@100", "Geração de candidatos (top 100)"
            ),
            _montar_grafico_svg(
                celulas_seg, "ndcg", 10, "NDCG@10", "Qualidade da ordenação (top 10)"
            ),
        ]

    def _opcoes_filtro(lista: tuple[str, ...]) -> list[dict[str, Any]]:
        saida = []
        for seg_id in lista:
            if seg_id not in dados["segmentos_presentes"]:
                continue
            n_val = dados["n_consultas"].get(seg_id)
            saida.append(
                {
                    "id": seg_id,
                    "rotulo": ROTULOS_SEGMENTO[seg_id],
                    "n_fmt": fmt_int(n_val) if n_val is not None else None,
                    "ativo": seg_id == seg_ativo,
                }
            )
        return saida

    tem_algum_com_reviews = any(
        (celulas_seg.get(m, {}).get((met, k), {}).get("com") is not None)
        for m in METODOS_COMPARADOS
        for met, k, _, _ in METRICAS_RANKING
    )
    tem_ic_inclui_zero = any(
        linha["ic_inclui_zero"]
        for bloco in blocos_tabela
        for linha in bloco["linhas"]
    )

    ctx = contexto_base(
        request,
        titulo_pagina="Métricas na validação — Amazontins",
    )
    ctx.update(
        {
            "dados": dados,
            "veredito": veredito,
            "segmento_ativo": seg_ativo,
            "segmento_rotulo": ROTULOS_SEGMENTO.get(seg_ativo, seg_ativo),
            "segmento_descricao": DESCRICOES_SEGMENTO.get(seg_ativo, ""),
            "segmento_n_fmt": fmt_int(dados["n_consultas"].get(seg_ativo)),
            "filtros_principais": _opcoes_filtro(SEGMENTOS_PRINCIPAIS),
            "filtros_secundarios": _opcoes_filtro(SEGMENTOS_SECUNDARIOS),
            "blocos_tabela": blocos_tabela,
            "graficos": graficos,
            "tem_algum_com_reviews": tem_algum_com_reviews,
            "tem_ic_inclui_zero": tem_ic_inclui_zero,
            "explicacoes_metricas": EXPLICACOES_METRICAS,
            "fmt_int": fmt_int,
            "fmt_num": fmt_num,
        }
    )

    if request.headers.get("HX-Request") == "true":
        return templates.TemplateResponse(request, "partials/metricas_segmento.html", ctx)
    return templates.TemplateResponse(request, "metricas.html", ctx)
