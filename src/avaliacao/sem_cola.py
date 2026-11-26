"""Modo "sem cola" — avaliação da dependência de menção ao título na validação (T09).

Remove o título do jogo correto das consultas de validação que o citam
(``cita_titulo == True``), usando a mesma limpeza e o mesmo critério de
correspondência de ``src/dados/texto.py`` (T01). Executa os motores disponíveis
(popularidade, TF-IDF e BM25) um por vez e em lotes, confere se os resultados
"antes" reproduzem ``artefatos/resultados/{metodo}_val.parquet`` e mede o
impacto antes x depois com intervalo de confiança de 95% por bootstrap pareado.

Restrições importantes:
- Opera **somente sobre a validação** (nunca lê nem avalia o teste).
- Nunca sobrescreve arquivos existentes em ``artefatos/``; toda saída é gravada
  em ``artefatos/sem_cola/`` (ou no diretório passado em ``--saida``).

Uso:
    python -m src.avaliacao.sem_cola
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from src.contratos import (
    Buscador,
    ErroContrato,
    validar_dataframe,
    validar_parquet,
)
from src.dados.texto import (
    consulta_cita_titulo,
    limpar_html,
    limpar_titulo,
    normalizar_texto,
)

METODOS_PADRAO: tuple[str, ...] = ("popularidade", "tfidf", "bm25")
METRICAS_COMPARACAO: tuple[tuple[str, int], ...] = (
    ("recall", 100),
    ("ndcg", 10),
    ("recall", 10),
    ("mrr", 10),
)
KS_SEM_COLA: tuple[int, ...] = (10, 100)
TAMANHO_LOTE_PADRAO: int = 128
TOLERANCIA_SCORE_CONFERENCIA: float = 1e-5
TOLERANCIA_METRICA_CONFERENCIA: float = 1e-9

# Caractere alfanumérico Unicode (equivalente ao que sobrevive a normalizar_texto)
_RE_CARACTERE_TOKEN = re.compile(r"[^\W_]", re.UNICODE)
_PONTUACAO_FECHAMENTO = ",.;:!?)]}"
_PONTUACAO_ABERTURA = "([{"


@dataclass(frozen=True)
class ConferenciaAntes:
    """Resultado da conferência entre os resultados 'antes' gerados e os oficiais."""

    metodo: str
    n_consultas_afetadas: int
    n_linhas_oficial: int
    n_linhas_recalculado: int
    ranking_identico: bool
    max_diff_score: float
    scores_compativeis: bool
    metricas_batem_oficial: bool | None
    detalhes: str

    def para_dict(self) -> dict[str, Any]:
        return {
            "metodo": self.metodo,
            "n_consultas_afetadas": self.n_consultas_afetadas,
            "n_linhas_oficial": self.n_linhas_oficial,
            "n_linhas_recalculado": self.n_linhas_recalculado,
            "ranking_identico": self.ranking_identico,
            "max_diff_score": self.max_diff_score,
            "scores_compativeis": self.scores_compativeis,
            "metricas_batem_oficial": self.metricas_batem_oficial,
            "detalhes": self.detalhes,
        }


# ---------------------------------------------------------------------------
# 1. Remoção cirúrgica do título (mesma regra de src/dados/texto.py)
# ---------------------------------------------------------------------------


def _tokens_normalizados_com_span(texto: str) -> list[tuple[str, int, int]]:
    """Extrai tokens com a mesma regra de ``normalizar_texto`` e seus spans no original.

    Cada item é ``(token_normalizado, inicio, fim)`` com ``texto[inicio:fim]``
    cobrindo exatamente o token no texto original (incluindo apóstrofos internos
    como ``Assassin's``, mas sem englobar aspas externas ou pontuação vizinha).
    """
    tokens: list[tuple[str, int, int]] = []
    buffer: list[str] = []
    ini = -1
    fim = -1

    for i, ch in enumerate(texto):
        # Mesma regra de normalizar_texto: apóstrofos são removidos sem quebrar token
        if ch in ("'", "\u2019"):
            continue

        for c in ch.lower():
            if _RE_CARACTERE_TOKEN.match(c):
                if not buffer:
                    ini = i
                buffer.append(c)
                fim = i + 1
            elif buffer:
                tokens.append(("".join(buffer), ini, fim))
                buffer.clear()

    if buffer:
        tokens.append(("".join(buffer), ini, fim))

    return tokens


def _juntar_emenda(esquerda: str, direita: str) -> str:
    """Une dois trechos vizinhos após remover um span, sem mexer no resto do texto."""
    if not esquerda:
        return direita.lstrip()
    if not direita:
        return esquerda.rstrip()
    if esquerda[-1].isspace() and direita[0].isspace():
        return esquerda.rstrip() + " " + direita.lstrip()
    if esquerda[-1].isspace() and direita[0] in _PONTUACAO_FECHAMENTO:
        return esquerda.rstrip() + direita
    if esquerda[-1] in _PONTUACAO_ABERTURA and direita[0].isspace():
        return esquerda + direita.lstrip()
    if esquerda[-1].isalnum() and direita[0].isalnum():
        return esquerda + " " + direita
    return esquerda + direita


def _remover_ocorrencias_uma_passada(
    texto: str,
    tokens_alvo: list[str],
) -> tuple[str, int]:
    """Remove todas as ocorrências de ``tokens_alvo`` em ``texto`` em uma passada."""
    tokens_texto = _tokens_normalizados_com_span(texto)
    m = len(tokens_alvo)
    if m == 0 or len(tokens_texto) < m:
        return texto, 0

    palavras = [t[0] for t in tokens_texto]
    spans: list[tuple[int, int]] = []
    for j in range(len(palavras) - m + 1):
        if palavras[j : j + m] == tokens_alvo:
            spans.append((tokens_texto[j][1], tokens_texto[j + m - 1][2]))

    if not spans:
        return texto, 0

    # Mescla eventuais ocorrências sobrepostas (ex.: título "a b a" em "a b a b a")
    mesclados: list[tuple[int, int]] = []
    for ini, fim in spans:
        if mesclados and ini <= mesclados[-1][1]:
            mesclados[-1] = (mesclados[-1][0], max(mesclados[-1][1], fim))
        else:
            mesclados.append((ini, fim))

    resultado = texto[: mesclados[0][0]]
    for idx, (_, fim) in enumerate(mesclados):
        prox_ini = mesclados[idx + 1][0] if idx + 1 < len(mesclados) else len(texto)
        resultado = _juntar_emenda(resultado, texto[fim:prox_ini])

    return resultado.strip(), len(mesclados)


def remover_titulo(texto_consulta: str, titulo_jogo: str) -> str:
    """Remove todas as menções ao título limpo de ``titulo_jogo`` em ``texto_consulta``.

    Usa exatamente ``limpar_titulo`` e ``consulta_cita_titulo`` de ``src/dados/texto.py``:
    - Se a consulta não cita o título, devolve ``texto_consulta`` **inalterado**.
    - Se cita, apaga apenas os trechos correspondentes ao título (preservando o
      restante do texto original, caixa e pontuação) e repete se a remoção unir
      trechos que voltem a formar o título.
    """
    if not texto_consulta or not titulo_jogo:
        return texto_consulta

    titulo_limpo = limpar_titulo(titulo_jogo)
    if not titulo_limpo or not consulta_cita_titulo(texto_consulta, titulo_jogo):
        return texto_consulta

    tokens_alvo = titulo_limpo.split()
    atual = texto_consulta

    for _ in range(16):
        novo, n_removidos = _remover_ocorrencias_uma_passada(atual, tokens_alvo)
        if n_removidos == 0:
            # Caso raro em que marca/entidade HTML quebrava o título no texto bruto
            sem_html = limpar_html(atual)
            if sem_html != atual:
                atual = sem_html
                continue
            break
        if novo == atual:
            break
        atual = novo
        if not consulta_cita_titulo(atual, titulo_jogo):
            break

    return atual


# ---------------------------------------------------------------------------
# 2. Diagnóstico de remoção e menções parciais remanescentes
# ---------------------------------------------------------------------------


def medir_mencoes_parciais(
    consultas_afetadas_antes: pd.DataFrame,
    consultas_afetadas_depois: pd.DataFrame,
    titulos_por_asin: dict[str, str],
    *,
    max_exemplos: int = 10,
) -> dict[str, Any]:
    """Mede menções parciais ao nome do jogo que permanecem após remover o título.

    Três critérios objetivos sobre ``limpar_titulo(titulo)`` (sem lista manual):
    1. ``palavra_significativa``: ao menos 1 token do título limpo com ``len >= 3``,
       não puramente numérico e fora de ``ENGLISH_STOP_WORDS`` presente no texto
       pós-remoção (estimativa ampla; pode incluir palavras comuns como "great").
    2. ``bigrama_titulo``: ao menos 1 par consecutivo de tokens do título limpo
       (com ao menos uma palavra não-stopword) presente no texto pós-remoção
       (estimativa estrita de menção parcial multi-palavra).
    3. ``sigla_titulo``: para títulos com >= 2 tokens, a sigla das iniciais
       (``len >= 2``, não numérica e fora de stopwords) presente no texto pós-remoção.
    """
    n_afetadas = len(consultas_afetadas_depois)
    cont_palavra = 0
    cont_bigrama = 0
    cont_sigla = 0
    cont_uniao = 0

    exemplos_bigrama: list[dict[str, Any]] = []
    exemplos_palavra: list[dict[str, Any]] = []
    exemplos_sigla: list[dict[str, Any]] = []

    textos_antes = consultas_afetadas_antes["texto"].astype(str).tolist()
    for row, texto_antes in zip(
        consultas_afetadas_depois.itertuples(index=False),
        textos_antes,
        strict=True,
    ):
        qid = str(row.query_id)
        asin = str(row.parent_asin)
        texto_depois = str(row.texto)
        titulo_orig = titulos_por_asin[asin]
        titulo_limpo = limpar_titulo(titulo_orig)
        toks_titulo = titulo_limpo.split()

        texto_norm = normalizar_texto(texto_depois)
        toks_depois = set(texto_norm.split())
        texto_espacado = f" {texto_norm} "

        palavras_sig = [
            t
            for t in dict.fromkeys(toks_titulo)
            if len(t) >= 3 and not t.isdigit() and t not in ENGLISH_STOP_WORDS
        ]
        palavras_presentes = [t for t in palavras_sig if t in toks_depois]

        bigramas_candidatos = [
            f"{toks_titulo[i]} {toks_titulo[i + 1]}"
            for i in range(len(toks_titulo) - 1)
            if (
                toks_titulo[i] not in ENGLISH_STOP_WORDS
                or toks_titulo[i + 1] not in ENGLISH_STOP_WORDS
            )
        ]
        bigramas_presentes = [
            b for b in dict.fromkeys(bigramas_candidatos) if f" {b} " in texto_espacado
        ]

        sigla = "".join(t[0] for t in toks_titulo if t)
        tem_sigla = (
            len(toks_titulo) >= 2
            and len(sigla) >= 2
            and not sigla.isdigit()
            and sigla not in ENGLISH_STOP_WORDS
            and sigla in toks_depois
        )

        tem_palavra = bool(palavras_presentes)
        tem_bigrama = bool(bigramas_presentes)

        if tem_palavra:
            cont_palavra += 1
        if tem_bigrama:
            cont_bigrama += 1
        if tem_sigla:
            cont_sigla += 1
        if tem_palavra or tem_bigrama or tem_sigla:
            cont_uniao += 1

        registro = {
            "query_id": qid,
            "parent_asin": asin,
            "titulo": titulo_orig,
            "titulo_limpo": titulo_limpo,
            "palavras_presentes": palavras_presentes,
            "bigramas_presentes": bigramas_presentes,
            "sigla_presente": sigla if tem_sigla else None,
            "texto_antes": texto_antes,
            "texto_depois": texto_depois,
        }
        if tem_bigrama and len(exemplos_bigrama) < max_exemplos:
            exemplos_bigrama.append(registro)
        if tem_palavra and not tem_bigrama and len(exemplos_palavra) < max_exemplos:
            exemplos_palavra.append(registro)
        if tem_sigla and len(exemplos_sigla) < max_exemplos:
            exemplos_sigla.append(registro)

    taxa = lambda x: (float(x) / float(n_afetadas)) if n_afetadas > 0 else 0.0
    return {
        "n_afetadas": n_afetadas,
        "com_palavra_significativa": cont_palavra,
        "taxa_palavra_significativa": taxa(cont_palavra),
        "com_bigrama_titulo": cont_bigrama,
        "taxa_bigrama_titulo": taxa(cont_bigrama),
        "com_sigla_titulo": cont_sigla,
        "taxa_sigla_titulo": taxa(cont_sigla),
        "com_alguma_mencao_parcial": cont_uniao,
        "taxa_alguma_mencao_parcial": taxa(cont_uniao),
        "exemplos_bigrama": exemplos_bigrama,
        "exemplos_palavra": exemplos_palavra,
        "exemplos_sigla": exemplos_sigla,
    }


def gerar_consultas_sem_cola(
    consultas_val: pd.DataFrame,
    catalogo: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Constrói ``consultas_val_sem_cola`` (mesmo esquema e ``query_id``) e estatísticas.

    A coluna ``cita_titulo`` é preservada com o valor original de ``consultas_val``
    para que o segmento ``com_titulo`` em ``avaliar_metodo`` continue identificando
    exatamente o grupo afetado pela remoção (e o motor neural saiba quais linhas
    tiveram o texto alterado).
    """
    validar_dataframe(consultas_val, "consultas")
    validar_dataframe(catalogo, "catalogo")

    titulos_por_asin = dict(
        zip(
            catalogo["parent_asin"].astype(str),
            catalogo["titulo"].fillna("").astype(str),
        )
    )

    asins_faltando = set(consultas_val["parent_asin"].astype(str)) - set(titulos_por_asin)
    if asins_faltando:
        raise ErroContrato(
            f"Consultas referenciam {len(asins_faltando)} parent_asin ausente(s) do catálogo."
        )

    novos_textos: list[str] = []
    n_cita_titulo = 0
    n_alteradas_no_grupo = 0
    n_alteradas_fora_grupo = 0
    n_ainda_cita = 0
    tamanhos_antes_afetadas: list[int] = []
    tamanhos_depois_afetadas: list[int] = []
    palavras_antes_afetadas: list[int] = []
    palavras_depois_afetadas: list[int] = []
    qids_afetadas_vazias: list[str] = []
    qids_afetadas_lt20: list[str] = []
    qids_afetadas_lt50: list[str] = []
    qids_afetadas_lt100: list[str] = []

    for row in consultas_val.itertuples(index=False):
        qid = str(row.query_id)
        texto_orig = str(row.texto)
        titulo = titulos_por_asin[str(row.parent_asin)]
        cita = bool(row.cita_titulo)

        if cita:
            n_cita_titulo += 1
            texto_novo = remover_titulo(texto_orig, titulo)
            if texto_novo != texto_orig:
                n_alteradas_no_grupo += 1
            if consulta_cita_titulo(texto_novo, titulo):
                n_ainda_cita += 1

            tam_novo = len(texto_novo)
            tamanhos_antes_afetadas.append(len(texto_orig))
            tamanhos_depois_afetadas.append(tam_novo)
            palavras_antes_afetadas.append(len(texto_orig.split()))
            palavras_depois_afetadas.append(len(texto_novo.split()))

            if not texto_novo.strip():
                qids_afetadas_vazias.append(qid)
            if tam_novo < 20:
                qids_afetadas_lt20.append(qid)
            if tam_novo < 50:
                qids_afetadas_lt50.append(qid)
            if tam_novo < config.TAMANHO_MIN_CONSULTA:
                qids_afetadas_lt100.append(qid)
        else:
            texto_novo = remover_titulo(texto_orig, titulo)
            if texto_novo != texto_orig:
                n_alteradas_fora_grupo += 1

        novos_textos.append(texto_novo)

    consultas_sem_cola = consultas_val.copy()
    consultas_sem_cola["texto"] = novos_textos
    validar_dataframe(consultas_sem_cola, "consultas")

    stats = {
        "n_total_val": int(len(consultas_val)),
        "n_cita_titulo": int(n_cita_titulo),
        "taxa_cita_titulo": float(n_cita_titulo) / float(len(consultas_val))
        if len(consultas_val)
        else 0.0,
        "n_texto_alterado": int(n_alteradas_no_grupo),
        "n_alteradas_fora_grupo": int(n_alteradas_fora_grupo),
        "n_ainda_cita_titulo_pos_remocao": int(n_ainda_cita),
        "n_vazias_pos_remocao": int(len(qids_afetadas_vazias)),
        "n_menores_20_chars": int(len(qids_afetadas_lt20)),
        "n_menores_50_chars": int(len(qids_afetadas_lt50)),
        "n_menores_100_chars": int(len(qids_afetadas_lt100)),
        "comprimento_chars_antes": _resumir_serie(tamanhos_antes_afetadas),
        "comprimento_chars_depois": _resumir_serie(tamanhos_depois_afetadas),
        "comprimento_palavras_antes": _resumir_serie(palavras_antes_afetadas),
        "comprimento_palavras_depois": _resumir_serie(palavras_depois_afetadas),
        "qids_menores_100_chars": qids_afetadas_lt100,
    }
    return consultas_sem_cola, stats


def _resumir_serie(valores: list[int]) -> dict[str, float | int | None]:
    if not valores:
        return {"min": None, "mediana": None, "media": None, "max": None}
    arr = np.asarray(valores, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "mediana": float(np.median(arr)),
        "media": float(arr.mean()),
        "max": int(arr.max()),
    }


# ---------------------------------------------------------------------------
# 3. Execução em lotes dos motores (um por vez) e conferência do "antes"
# ---------------------------------------------------------------------------


def _instanciar_motor(metodo: str, dir_artefatos: Path) -> Buscador:
    """Instancia um motor novo com os parâmetros padrão atuais (sem poluir cache global)."""
    if metodo == "popularidade":
        return BuscadorPopularidade(dir_artefatos)
    if metodo == "tfidf":
        return BuscadorTFIDF(dir_artefatos)
    if metodo == "bm25":
        return BuscadorBM25(dir_artefatos)
    raise ValueError(
        f"Método desconhecido para o modo sem cola: {metodo!r}. "
        f"Disponíveis: {list(METODOS_PADRAO)}."
    )


def _executar_buscas_em_lotes(
    motor: Buscador,
    query_ids: list[str],
    textos: list[str],
    *,
    k: int = config.TOP_K_PADRAO,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
) -> pd.DataFrame:
    """Executa ``motor`` sobre ``textos`` em lotes para manter o pico de RAM baixo."""
    if len(query_ids) != len(textos):
        raise ValueError("query_ids e textos devem ter o mesmo tamanho.")
    if not textos:
        return resultados_para_dataframe([], [])

    partes: list[pd.DataFrame] = []
    usa_lote = hasattr(motor, "buscar_lote")

    for inicio in range(0, len(textos), tamanho_lote):
        fim = min(inicio + tamanho_lote, len(textos))
        bloco_qids = query_ids[inicio:fim]
        bloco_textos = textos[inicio:fim]

        if usa_lote:
            listas = motor.buscar_lote(bloco_textos, k, tamanho_lote=tamanho_lote)
        else:
            listas = [motor.buscar(t, k) for t in bloco_textos]

        partes.append(resultados_para_dataframe(bloco_qids, listas))

    df = pd.concat(partes, ignore_index=True)
    validar_dataframe(df, "resultados")
    return df


def conferir_resultados_antes(
    metodo: str,
    resultados_oficial_afetadas: pd.DataFrame,
    resultados_recalculado_afetadas: pd.DataFrame,
    n_consultas_afetadas: int,
    *,
    metricas_calculadas_antes: pd.DataFrame | None = None,
    metricas_oficiais: pd.DataFrame | None = None,
) -> ConferenciaAntes:
    """Confere se os resultados 'antes' reproduzem ``artefatos/resultados/{metodo}_val.parquet``."""
    of = (
        resultados_oficial_afetadas.sort_values(
            by=["query_id", "posicao"], kind="mergesort"
        )
        .reset_index(drop=True)
    )
    rec = (
        resultados_recalculado_afetadas.sort_values(
            by=["query_id", "posicao"], kind="mergesort"
        )
        .reset_index(drop=True)
    )

    n_of = len(of)
    n_rec = len(rec)
    ranking_identico = False
    max_diff_score = float("inf")
    scores_compativeis = False
    detalhes_lista: list[str] = []

    if n_of != n_rec:
        detalhes_lista.append(
            f"Número de linhas diverge: oficial={n_of}, recalculado={n_rec}."
        )
    elif n_of == 0:
        ranking_identico = True
        max_diff_score = 0.0
        scores_compativeis = True
    else:
        mesmo_qid = (of["query_id"].astype(str) == rec["query_id"].astype(str)).all()
        mesma_pos = (of["posicao"].astype(int) == rec["posicao"].astype(int)).all()
        mesmo_asin = (
            of["parent_asin"].astype(str) == rec["parent_asin"].astype(str)
        ).all()
        ranking_identico = bool(mesmo_qid and mesma_pos and mesmo_asin)
        if not ranking_identico:
            n_div = int(
                (
                    (of["query_id"].astype(str) != rec["query_id"].astype(str))
                    | (of["posicao"].astype(int) != rec["posicao"].astype(int))
                    | (of["parent_asin"].astype(str) != rec["parent_asin"].astype(str))
                ).sum()
            )
            detalhes_lista.append(
                f"Ranking diverge em {n_div} de {n_of} linha(s)."
            )

        diff_scores = np.abs(
            of["score"].to_numpy(dtype=np.float64)
            - rec["score"].to_numpy(dtype=np.float64)
        )
        max_diff_score = float(diff_scores.max()) if diff_scores.size else 0.0
        scores_compativeis = bool(max_diff_score <= TOLERANCIA_SCORE_CONFERENCIA)
        if not scores_compativeis:
            detalhes_lista.append(
                f"Score diverge em até {max_diff_score:.6g} "
                f"(tolerância={TOLERANCIA_SCORE_CONFERENCIA})."
            )

    metricas_batem: bool | None = None
    if metricas_calculadas_antes is not None and metricas_oficiais is not None:
        sub_of = metricas_oficiais[
            (metricas_oficiais["split"] == "val")
            & (metricas_oficiais["metodo"] == metodo)
            & (metricas_oficiais["segmento"] == "com_titulo")
        ]
        if not sub_of.empty:
            ok_met = True
            for metrica, k in METRICAS_COMPARACAO:
                v_of = sub_of[
                    (sub_of["metrica"] == metrica) & (sub_of["k"] == k)
                ]["valor"]
                v_calc = metricas_calculadas_antes[
                    (metricas_calculadas_antes["segmento"] == "com_titulo")
                    & (metricas_calculadas_antes["metrica"] == metrica)
                    & (metricas_calculadas_antes["k"] == k)
                ]["valor"]
                if len(v_of) == 1 and len(v_calc) == 1:
                    diff = abs(float(v_of.iloc[0]) - float(v_calc.iloc[0]))
                    if diff > TOLERANCIA_METRICA_CONFERENCIA:
                        ok_met = False
                        detalhes_lista.append(
                            f"{metrica}@{k} em com_titulo diverge de metricas.parquet: "
                            f"oficial={float(v_of.iloc[0]):.6f}, calculado={float(v_calc.iloc[0]):.6f}."
                        )
            metricas_batem = ok_met

    if not detalhes_lista:
        detalhes = (
            f"OK: ranking idêntico em todas as {n_of} linhas das "
            f"{n_consultas_afetadas} consultas afetadas "
            f"(max_diff_score={max_diff_score:.2e})."
        )
    else:
        detalhes = " ".join(detalhes_lista)

    return ConferenciaAntes(
        metodo=metodo,
        n_consultas_afetadas=n_consultas_afetadas,
        n_linhas_oficial=n_of,
        n_linhas_recalculado=n_rec,
        ranking_identico=ranking_identico,
        max_diff_score=max_diff_score,
        scores_compativeis=scores_compativeis,
        metricas_batem_oficial=metricas_batem,
        detalhes=detalhes,
    )


def substituir_resultados_afetadas(
    resultados_antes_todos: pd.DataFrame,
    resultados_depois_afetadas: pd.DataFrame,
    qids_afetadas: set[str],
) -> pd.DataFrame:
    """Monta os resultados completos pós-remoção preservando as consultas inalteradas."""
    mantidos = resultados_antes_todos[
        ~resultados_antes_todos["query_id"].astype(str).isin(qids_afetadas)
    ]
    combinado = pd.concat([mantidos, resultados_depois_afetadas], ignore_index=True)
    combinado = combinado.sort_values(
        by=["query_id", "posicao"], kind="mergesort"
    ).reset_index(drop=True)
    validar_dataframe(combinado, "resultados")
    return combinado


# ---------------------------------------------------------------------------
# 4. Avaliação pareada (reutilizando src/avaliacao/metricas.py)
# ---------------------------------------------------------------------------


def _series_por_consulta_alinhadas(
    consultas_ordenadas: pd.DataFrame,
    resultados: pd.DataFrame,
    df_metricas_avaliacao: pd.DataFrame,
) -> np.ndarray:
    """Extrai a matriz ``(n_consultas, 4)`` de métricas por consulta para o bootstrap pareado.

    Reutiliza ``avaliar_metodo`` como fonte de verdade: valida por asserção que
    a média de cada coluna em ``todos`` e em ``com_titulo`` coincide exatamente
    com os valores já computados por ``src/avaliacao/metricas.py``.
    """
    n = len(consultas_ordenadas)
    qids = consultas_ordenadas["query_id"].astype(str).tolist()
    alvos = consultas_ordenadas["parent_asin"].astype(str).tolist()
    qid_para_idx = {qid: i for i, qid in enumerate(qids)}

    pos_alvo = np.zeros(n, dtype=np.int32)
    if not resultados.empty:
        res_q = resultados["query_id"].astype(str).to_numpy()
        res_a = resultados["parent_asin"].astype(str).to_numpy()
        res_p = resultados["posicao"].to_numpy(dtype=np.int32)
        for q, a, p in zip(res_q, res_a, res_p, strict=True):
            idx = qid_para_idx.get(q)
            if idx is not None and a == alvos[idx]:
                pos_alvo[idx] = p

    colunas: list[np.ndarray] = []
    pos_f = pos_alvo.astype(np.float64)
    for metrica, k in METRICAS_COMPARACAO:
        acertou = (pos_alvo > 0) & (pos_alvo <= k)
        pos_segura = np.where(acertou, pos_f, 1.0)
        if metrica == "recall":
            col = acertou.astype(np.float64)
        elif metrica == "ndcg":
            col = np.where(acertou, 1.0 / np.log2(pos_segura + 1.0), 0.0)
        elif metrica == "mrr":
            col = np.where(acertou, 1.0 / pos_segura, 0.0)
        else:
            raise ValueError(f"Métrica não suportada: {metrica!r}")
        colunas.append(col)

    matriz = np.column_stack(colunas) if n > 0 else np.zeros((0, len(METRICAS_COMPARACAO)))

    # Conferência matemática contra avaliar_metodo (src/avaliacao/metricas.py)
    mask_com_titulo = consultas_ordenadas["cita_titulo"].to_numpy(dtype=bool)
    for seg_nome, mask in (("todos", np.ones(n, dtype=bool)), ("com_titulo", mask_com_titulo)):
        if not np.any(mask):
            continue
        for col_i, (metrica, k) in enumerate(METRICAS_COMPARACAO):
            linha_ref = df_metricas_avaliacao[
                (df_metricas_avaliacao["segmento"] == seg_nome)
                & (df_metricas_avaliacao["metrica"] == metrica)
                & (df_metricas_avaliacao["k"] == k)
            ]
            assert len(linha_ref) == 1
            media_ref = float(linha_ref["valor"].iloc[0])
            media_local = float(matriz[mask, col_i].mean())
            assert abs(media_ref - media_local) < 1e-12, (
                f"Divergência interna em {seg_nome}/{metrica}@{k}: "
                f"avaliar_metodo={media_ref} vs local={media_local}"
            )

    return matriz


def _pegar_metrica_avaliacao(
    df_metricas: pd.DataFrame,
    segmento: str,
    metrica: str,
    k: int,
) -> tuple[float, float | None, float | None, int]:
    sub = df_metricas[
        (df_metricas["segmento"] == segmento)
        & (df_metricas["metrica"] == metrica)
        & (df_metricas["k"] == k)
    ]
    if len(sub) != 1:
        raise ErroContrato(
            f"Esperada 1 linha para ({segmento}, {metrica}, k={k}), encontradas {len(sub)}."
        )
    row = sub.iloc[0]
    ic_inf = None if pd.isna(row["ic_inf"]) else float(row["ic_inf"])
    ic_sup = None if pd.isna(row["ic_sup"]) else float(row["ic_sup"])
    return float(row["valor"]), ic_inf, ic_sup, int(row["n_consultas"])


def _comparar_pareado_matrizes(
    matriz_a: np.ndarray,
    matriz_b: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula média e IC 95% por bootstrap pareado para ``matriz_a - matriz_b``."""
    dif = matriz_a - matriz_b
    if len(dif) == 0:
        n_cols = dif.shape[1]
        zeros = np.zeros(n_cols, dtype=np.float64)
        nans = np.full(n_cols, np.nan, dtype=np.float64)
        return zeros, nans, nans.copy()
    medias = dif.mean(axis=0)
    ic_inf, ic_sup = bootstrap_ic_matriz(
        dif,
        n_bootstrap=n_bootstrap,
        nivel=0.95,
        seed=seed,
    )
    return medias, ic_inf, ic_sup


# ---------------------------------------------------------------------------
# 5. Pipeline principal do modo "sem cola" (somente validação)
# ---------------------------------------------------------------------------


def executar_sem_cola(
    *,
    dir_artefatos: Path | None = None,
    dir_saida: Path | None = None,
    metodos: list[str] | tuple[str, ...] = METODOS_PADRAO,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    n_bootstrap: int = N_BOOTSTRAP_PADRAO,
    seed: int = SEED_PADRAO,
    salvar: bool = True,
) -> dict[str, Any]:
    """Executa o experimento completo do modo 'sem cola' na validação."""
    t_inicio = time.perf_counter()
    pasta_artefatos = resolver_dir_artefatos(dir_artefatos)
    pasta_saida = (
        Path(dir_saida).expanduser().resolve()
        if dir_saida is not None
        else (pasta_artefatos / "sem_cola").resolve()
    )
    # Proteção extra: nunca gravar diretamente na raiz de artefatos/ nem em artefatos/resultados/
    if pasta_saida == pasta_artefatos or pasta_saida == (pasta_artefatos / "resultados"):
        raise ValueError(
            "O diretório de saída do modo sem cola não pode ser artefatos/ nem artefatos/resultados/."
        )

    metodos_lista = list(dict.fromkeys(metodos))
    for m in metodos_lista:
        if m not in METODOS_PADRAO:
            raise ValueError(
                f"Método inválido: {m!r}. Use subconjunto de {list(METODOS_PADRAO)}."
            )

    # Leitura SOMENTE da validação (nunca lê consultas_test nem *_test.parquet)
    catalogo = validar_parquet(pasta_artefatos / "catalogo.parquet", "catalogo")
    consultas_val = validar_parquet(
        pasta_artefatos / "consultas_val.parquet", "consultas"
    )
    popularidade = validar_parquet(
        pasta_artefatos / "popularidade.parquet", "popularidade"
    )

    tabelas_salvaguarda: dict[str, pd.DataFrame] = {
        "catalogo": catalogo,
        "consultas_val": consultas_val,
        "popularidade": popularidade,
    }

    resultados_antes_por_metodo: dict[str, pd.DataFrame] = {}
    for metodo in metodos_lista:
        caminho_res = pasta_artefatos / "resultados" / f"{metodo}_val.parquet"
        df_res = validar_parquet(caminho_res, "resultados")
        resultados_antes_por_metodo[metodo] = df_res
        tabelas_salvaguarda[f"resultados/{metodo}_val.parquet"] = df_res

    verificar_salvaguarda_sinteticos(pasta_artefatos, tabelas_salvaguarda)

    caminho_metricas_oficiais = pasta_artefatos / "metricas.parquet"
    metricas_oficiais = (
        validar_parquet(caminho_metricas_oficiais, "metricas")
        if caminho_metricas_oficiais.exists()
        else None
    )

    # 1. Remoção do título e diagnóstico
    consultas_sem_cola, stats_remocao = gerar_consultas_sem_cola(consultas_val, catalogo)

    titulos_por_asin = dict(
        zip(
            catalogo["parent_asin"].astype(str),
            catalogo["titulo"].fillna("").astype(str),
        )
    )
    mask_afetadas = consultas_val["cita_titulo"].to_numpy(dtype=bool)
    afetadas_antes = consultas_val.loc[mask_afetadas].reset_index(drop=True)
    afetadas_depois = consultas_sem_cola.loc[mask_afetadas].reset_index(drop=True)
    qids_afetadas_lista = afetadas_antes["query_id"].astype(str).tolist()
    qids_afetadas_set = set(qids_afetadas_lista)
    textos_afetadas_antes = afetadas_antes["texto"].astype(str).tolist()
    textos_afetadas_depois = afetadas_depois["texto"].astype(str).tolist()

    mencoes_parciais = medir_mencoes_parciais(
        afetadas_antes,
        afetadas_depois,
        titulos_por_asin,
    )

    if salvar:
        pasta_saida.mkdir(parents=True, exist_ok=True)
        (pasta_saida / "resultados").mkdir(parents=True, exist_ok=True)
        consultas_sem_cola.to_parquet(
            pasta_saida / "consultas_val_sem_cola.parquet", index=False
        )

    # 2. Rodar um motor por vez (conferência do "antes" + geração do "depois"), liberando RAM
    resultados_depois_por_metodo: dict[str, pd.DataFrame] = {}
    resultados_recalc_antes_afetadas: dict[str, pd.DataFrame] = {}
    tempos_motores: dict[str, dict[str, float]] = {}

    for metodo in metodos_lista:
        t_m0 = time.perf_counter()
        motor = _instanciar_motor(metodo, pasta_artefatos)
        t_idx = float(getattr(motor, "tempo_construcao_s", time.perf_counter() - t_m0))

        t_b0 = time.perf_counter()
        res_recalc_antes = _executar_buscas_em_lotes(
            motor,
            qids_afetadas_lista,
            textos_afetadas_antes,
            k=config.TOP_K_PADRAO,
            tamanho_lote=tamanho_lote,
        )
        res_depois_afetadas = _executar_buscas_em_lotes(
            motor,
            qids_afetadas_lista,
            textos_afetadas_depois,
            k=config.TOP_K_PADRAO,
            tamanho_lote=tamanho_lote,
        )
        t_busca = time.perf_counter() - t_b0

        # Libera o motor imediatamente antes de seguir para o próximo
        del motor
        gc.collect()

        res_depois_todos = substituir_resultados_afetadas(
            resultados_antes_por_metodo[metodo],
            res_depois_afetadas,
            qids_afetadas_set,
        )
        resultados_recalc_antes_afetadas[metodo] = res_recalc_antes
        resultados_depois_por_metodo[metodo] = res_depois_todos
        tempos_motores[metodo] = {
            "construcao_s": round(t_idx, 3),
            "busca_afetadas_antes_e_depois_s": round(t_busca, 3),
        }

        if salvar:
            res_depois_todos.to_parquet(
                pasta_saida / "resultados" / f"{metodo}_val_sem_cola.parquet",
                index=False,
            )

    # 3. Avaliação oficial com src/avaliacao/metricas.py + bootstrap pareado
    indice_tfidf = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo)
    novidade_por_item = calcular_novidade_por_item(catalogo, popularidade)

    consultas_ordenadas = consultas_val.sort_values(
        "query_id", kind="mergesort"
    ).reset_index(drop=True)
    mask_com_titulo_ord = consultas_ordenadas["cita_titulo"].to_numpy(dtype=bool)

    conferencias: dict[str, ConferenciaAntes] = {}
    linhas_comparacao: list[dict[str, Any]] = []
    series_antes_por_metodo: dict[str, np.ndarray] = {}
    series_depois_por_metodo: dict[str, np.ndarray] = {}

    for metodo in metodos_lista:
        df_met_antes = avaliar_metodo(
            metodo,
            "val",
            catalogo,
            consultas_val,
            popularidade,
            resultados_antes_por_metodo[metodo],
            ks=KS_SEM_COLA,
            n_bootstrap=n_bootstrap,
            seed=seed,
            indice_tfidf=indice_tfidf,
            novidade_por_item=novidade_por_item,
        )
        df_met_depois = avaliar_metodo(
            metodo,
            "val",
            catalogo,
            consultas_sem_cola,
            popularidade,
            resultados_depois_por_metodo[metodo],
            ks=KS_SEM_COLA,
            n_bootstrap=n_bootstrap,
            seed=seed,
            indice_tfidf=indice_tfidf,
            novidade_por_item=novidade_por_item,
        )

        # Conferência obrigatória do "antes"
        res_of_afetadas = resultados_antes_por_metodo[metodo][
            resultados_antes_por_metodo[metodo]["query_id"]
            .astype(str)
            .isin(qids_afetadas_set)
        ]
        conferencias[metodo] = conferir_resultados_antes(
            metodo,
            res_of_afetadas,
            resultados_recalc_antes_afetadas[metodo],
            len(qids_afetadas_lista),
            metricas_calculadas_antes=df_met_antes,
            metricas_oficiais=metricas_oficiais,
        )

        mat_antes = _series_por_consulta_alinhadas(
            consultas_ordenadas,
            resultados_antes_por_metodo[metodo],
            df_met_antes,
        )
        mat_depois = _series_por_consulta_alinhadas(
            consultas_ordenadas,
            resultados_depois_por_metodo[metodo],
            df_met_depois,
        )
        series_antes_por_metodo[metodo] = mat_antes
        series_depois_por_metodo[metodo] = mat_depois

        for grupo, seg_metricas, mask_grupo, seed_offset in (
            ("afetadas", "com_titulo", mask_com_titulo_ord, 0),
            ("todos", "todos", np.ones(len(consultas_ordenadas), dtype=bool), 100),
        ):
            dif_medias, dif_infs, dif_sups = _comparar_pareado_matrizes(
                mat_depois[mask_grupo],
                mat_antes[mask_grupo],
                n_bootstrap=n_bootstrap,
                seed=seed + seed_offset,
            )
            for col_i, (metrica, k) in enumerate(METRICAS_COMPARACAO):
                v_ant, inf_ant, sup_ant, n_seg = _pegar_metrica_avaliacao(
                    df_met_antes, seg_metricas, metrica, k
                )
                v_dep, inf_dep, sup_dep, _ = _pegar_metrica_avaliacao(
                    df_met_depois, seg_metricas, metrica, k
                )
                dif_val = float(dif_medias[col_i])
                dif_inf = None if np.isnan(dif_infs[col_i]) else float(dif_infs[col_i])
                dif_sup = None if np.isnan(dif_sups[col_i]) else float(dif_sups[col_i])
                var_rel = (100.0 * dif_val / v_ant) if v_ant > 0.0 else None

                linhas_comparacao.append(
                    {
                        "grupo": grupo,
                        "metodo": metodo,
                        "metrica": metrica,
                        "k": int(k),
                        "n_consultas": int(n_seg),
                        "antes": v_ant,
                        "antes_ic_inf": inf_ant,
                        "antes_ic_sup": sup_ant,
                        "depois": v_dep,
                        "depois_ic_inf": inf_dep,
                        "depois_ic_sup": sup_dep,
                        "diferenca": dif_val,
                        "dif_ic_inf": dif_inf,
                        "dif_ic_sup": dif_sup,
                        "variacao_relativa_pct": var_rel,
                    }
                )

    df_comparacao = pd.DataFrame(linhas_comparacao)

    # 4. Comparação pareada BM25 x TF-IDF no grupo afetado (antes, depois e diferença das quedas)
    linhas_bm25_tfidf: list[dict[str, Any]] = []
    if "bm25" in series_antes_por_metodo and "tfidf" in series_antes_por_metodo:
        bm25_ant = series_antes_por_metodo["bm25"][mask_com_titulo_ord]
        tfidf_ant = series_antes_por_metodo["tfidf"][mask_com_titulo_ord]
        bm25_dep = series_depois_por_metodo["bm25"][mask_com_titulo_ord]
        tfidf_dep = series_depois_por_metodo["tfidf"][mask_com_titulo_ord]

        n_af = int(mask_com_titulo_ord.sum())
        for condicao, mat_b, mat_t, seed_offset in (
            ("antes", bm25_ant, tfidf_ant, 200),
            ("depois", bm25_dep, tfidf_dep, 201),
            ("diferenca_quedas", bm25_dep - bm25_ant, tfidf_dep - tfidf_ant, 202),
        ):
            medias, infs, sups = _comparar_pareado_matrizes(
                mat_b,
                mat_t,
                n_bootstrap=n_bootstrap,
                seed=seed + seed_offset,
            )
            for col_i, (metrica, k) in enumerate(METRICAS_COMPARACAO):
                linhas_bm25_tfidf.append(
                    {
                        "condicao": condicao,
                        "comparacao": "bm25 - tfidf",
                        "metrica": metrica,
                        "k": int(k),
                        "n_consultas": n_af,
                        "bm25": float(mat_b[:, col_i].mean()) if n_af else 0.0,
                        "tfidf": float(mat_t[:, col_i].mean()) if n_af else 0.0,
                        "diferenca": float(medias[col_i]),
                        "dif_ic_inf": None if np.isnan(infs[col_i]) else float(infs[col_i]),
                        "dif_ic_sup": None if np.isnan(sups[col_i]) else float(sups[col_i]),
                    }
                )

    df_bm25_tfidf = pd.DataFrame(linhas_bm25_tfidf)

    duracao_s = time.perf_counter() - t_inicio

    resumo: dict[str, Any] = {
        "split": "val",
        "dir_artefatos": str(pasta_artefatos),
        "dir_saida": str(pasta_saida),
        "metodos": metodos_lista,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "tamanho_lote": int(tamanho_lote),
        "duracao_total_s": round(duracao_s, 3),
        "remocao": stats_remocao,
        "conferencia_antes": {m: c.para_dict() for m, c in conferencias.items()},
        "tempos_motores": tempos_motores,
        "comparacao_metodos": linhas_comparacao,
        "comparacao_bm25_tfidf": linhas_bm25_tfidf,
        "mencoes_parciais": mencoes_parciais,
    }

    if salvar:
        df_comparacao.to_parquet(pasta_saida / "comparacao_metodos.parquet", index=False)
        df_comparacao.to_csv(pasta_saida / "comparacao_metodos.csv", index=False)
        if not df_bm25_tfidf.empty:
            df_bm25_tfidf.to_parquet(
                pasta_saida / "comparacao_bm25_tfidf.parquet", index=False
            )
            df_bm25_tfidf.to_csv(pasta_saida / "comparacao_bm25_tfidf.csv", index=False)
        with open(pasta_saida / "resumo.json", "w", encoding="utf-8") as arq:
            json.dump(resumo, arq, ensure_ascii=False, indent=2)

    return resumo


# ---------------------------------------------------------------------------
# 6. Formatação de saída CLI
# ---------------------------------------------------------------------------


def _fmt_ic(val: float, inf: float | None, sup: float | None, *, sinal: bool = False) -> str:
    fmt = "{:+.4f}" if sinal else "{:.4f}"
    v = fmt.format(val)
    if inf is None or sup is None:
        return v
    return f"{v} [{fmt.format(inf)}; {fmt.format(sup)}]"


def _imprimir_relatorio(resumo: dict[str, Any]) -> None:
    rem = resumo["remocao"]
    print("=== Modo 'sem cola' — Validação (T09) ===")
    print(
        f"Consultas val: {rem['n_total_val']} | citam título: {rem['n_cita_titulo']} "
        f"({rem['taxa_cita_titulo'] * 100:.2f}%) | texto alterado: {rem['n_texto_alterado']} | "
        f"ainda citam após remoção: {rem['n_ainda_cita_titulo_pos_remocao']}"
    )
    print(
        f"Pós-remoção (afetadas): vazias={rem['n_vazias_pos_remocao']}, "
        f"<20 chars={rem['n_menores_20_chars']}, <50 chars={rem['n_menores_50_chars']}, "
        f"<100 chars={rem['n_menores_100_chars']} | "
        f"chars min/mediana: {rem['comprimento_chars_depois']['min']}/"
        f"{rem['comprimento_chars_depois']['mediana']}"
    )

    print("\n--- Conferência obrigatória do 'antes' ---")
    for metodo, conf in resumo["conferencia_antes"].items():
        status = "OK" if (conf["ranking_identico"] and conf["scores_compativeis"]) else "DIVERGIU"
        print(f"  [{metodo}] {status} — {conf['detalhes']}")

    df_comp = pd.DataFrame(resumo["comparacao_metodos"])
    for grupo, titulo in (
        ("afetadas", "Grupo afetado (cita_titulo == True)"),
        ("todos", "Todas as consultas de validação"),
    ):
        print(f"\n--- {titulo} ---")
        sub = df_comp[df_comp["grupo"] == grupo]
        for row in sub.itertuples(index=False):
            ant = _fmt_ic(row.antes, row.antes_ic_inf, row.antes_ic_sup)
            dep = _fmt_ic(row.depois, row.depois_ic_inf, row.depois_ic_sup)
            dif = _fmt_ic(row.diferenca, row.dif_ic_inf, row.dif_ic_sup, sinal=True)
            print(
                f"  {row.metodo:12s} | {row.metrica:6s}@{row.k:<3d} | "
                f"antes={ant} | depois={dep} | diff={dif}"
            )

    if resumo["comparacao_bm25_tfidf"]:
        print("\n--- Comparação pareada BM25 - TF-IDF (grupo afetado) ---")
        df_bt = pd.DataFrame(resumo["comparacao_bm25_tfidf"])
        for row in df_bt.itertuples(index=False):
            dif = _fmt_ic(row.diferenca, row.dif_ic_inf, row.dif_ic_sup, sinal=True)
            print(
                f"  {row.condicao:16s} | {row.metrica:6s}@{row.k:<3d} | "
                f"bm25={row.bm25:.4f} | tfidf={row.tfidf:.4f} | diff={dif}"
            )

    mp = resumo["mencoes_parciais"]
    print("\n--- Menções parciais que continuam após a remoção (grupo afetado) ---")
    print(
        f"  palavra significativa (>=3 chars, não stopword): "
        f"{mp['com_palavra_significativa']}/{mp['n_afetadas']} "
        f"({mp['taxa_palavra_significativa'] * 100:.1f}%)"
    )
    print(
        f"  bigrama contíguo do título: "
        f"{mp['com_bigrama_titulo']}/{mp['n_afetadas']} "
        f"({mp['taxa_bigrama_titulo'] * 100:.1f}%)"
    )
    print(
        f"  sigla do título: "
        f"{mp['com_sigla_titulo']}/{mp['n_afetadas']} "
        f"({mp['taxa_sigla_titulo'] * 100:.1f}%)"
    )
    print(
        f"  qualquer critério (união): "
        f"{mp['com_alguma_mencao_parcial']}/{mp['n_afetadas']} "
        f"({mp['taxa_alguma_mencao_parcial'] * 100:.1f}%)"
    )
    print(f"\nSaída gravada em: {resumo['dir_saida']} (tempo={resumo['duracao_total_s']:.2f}s)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Executa o modo 'sem cola' na validação: remove o título do jogo "
            "das consultas que o citam, roda os motores e compara antes x depois."
        )
    )
    parser.add_argument(
        "--artefatos",
        type=Path,
        default=None,
        help="Diretório de artefatos base (padrão: PROJETO_ARTEFATOS ou config.ARTEFATOS).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=None,
        help="Diretório de saída (padrão: <artefatos>/sem_cola).",
    )
    parser.add_argument(
        "--metodos",
        nargs="+",
        default=list(METODOS_PADRAO),
        choices=list(METODOS_PADRAO),
        help=f"Motores a avaliar (padrão: {' '.join(METODOS_PADRAO)}).",
    )
    parser.add_argument(
        "--tamanho-lote",
        type=int,
        default=TAMANHO_LOTE_PADRAO,
        help=f"Tamanho de lote nas buscas (padrão: {TAMANHO_LOTE_PADRAO}).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=N_BOOTSTRAP_PADRAO,
        help=f"Número de reamostras no bootstrap (padrão: {N_BOOTSTRAP_PADRAO}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED_PADRAO,
        help=f"Semente fixa do bootstrap (padrão: {SEED_PADRAO}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime o resumo completo em JSON em vez do relatório legível.",
    )
    args = parser.parse_args(argv)

    resumo = executar_sem_cola(
        dir_artefatos=args.artefatos,
        dir_saida=args.saida,
        metodos=args.metodos,
        tamanho_lote=args.tamanho_lote,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        salvar=True,
    )

    if args.json:
        print(json.dumps(resumo, ensure_ascii=False, indent=2))
    else:
        _imprimir_relatorio(resumo)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
