"""Cálculo das métricas de avaliação, intervalos de confiança e validações (T03).

Implementa as seis métricas do experimento para os cortes K em (5, 10, 20, 100)
e os cinco segmentos (todos, item_conhecido, item_novo, com_titulo, sem_titulo):

- Recuperação: Recall@K (= HitRate@K, há um item relevante por consulta)
- Ranking: NDCG@K e MRR@K
- Qualidade da lista: Cobertura@K, Novidade@K e Diversidade Intralista@K (ILD)

Todas as métricas por consulta recebem intervalo de confiança de 95% por
bootstrap com semente fixa. Cobertura é métrica agregada da lista (IC nulo).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.contratos import ErroContrato, validar_dataframe

PREFIXO_ASIN_SINTETICO: str = "B00GAME"

SEGMENTOS: tuple[str, ...] = (
    "todos",
    "item_conhecido",
    "item_novo",
    "com_titulo",
    "sem_titulo",
)

METRICAS_POR_CONSULTA: tuple[str, ...] = (
    "recall",
    "ndcg",
    "mrr",
    "novidade",
    "diversidade",
)

METRICAS_AGREGADAS: tuple[str, ...] = ("cobertura",)

TODAS_METRICAS: tuple[str, ...] = (
    "recall",
    "ndcg",
    "mrr",
    "cobertura",
    "novidade",
    "diversidade",
)

N_BOOTSTRAP_PADRAO: int = 1000
SEED_PADRAO: int = 42
TAMANHO_LOTE_ILD: int = 500
BLOCO_BOOTSTRAP: int = 250


def _amostra_exemplos(valores: list[str] | set[str], limite: int = 5) -> str:
    """Formata uma amostra curta de valores para mensagens de erro legíveis."""
    ordenados = sorted(str(v) for v in valores)
    if len(ordenados) <= limite:
        return ", ".join(ordenados)
    restante = len(ordenados) - limite
    return f"{', '.join(ordenados[:limite])} (+{restante} outro(s))"


def verificar_salvaguarda_sinteticos(
    dir_artefatos: Path,
    tabelas: dict[str, pd.DataFrame],
) -> None:
    """Recusa execução se a pasta oficial de artefatos contiver IDs sintéticos.

    A salvaguarda só atua quando ``dir_artefatos`` resolve para
    ``config.RAIZ / "artefatos"``. Em diretórios temporários (ex.: testes ou
    ``PROJETO_ARTEFATOS`` apontando para fixtures), IDs sintéticos são aceitos.
    """
    pasta_oficial = (config.RAIZ / "artefatos").resolve()
    pasta_atual = Path(dir_artefatos).resolve()
    if pasta_atual != pasta_oficial:
        return

    for nome, df in tabelas.items():
        if "parent_asin" not in df.columns or df.empty:
            continue
        serie = df["parent_asin"].dropna().astype(str)
        mask_sintetico = serie.str.startswith(PREFIXO_ASIN_SINTETICO)
        if mask_sintetico.any():
            exemplos = _amostra_exemplos(set(serie[mask_sintetico].tolist()))
            raise ErroContrato(
                f"Salvaguarda acionada: foram encontrados IDs sintéticos "
                f"(prefixo {PREFIXO_ASIN_SINTETICO!r}) na tabela {nome!r} dentro "
                f"do diretório oficial de artefatos ({pasta_oficial}). "
                f"Exemplos: {exemplos}. "
                "Use um diretório temporário (PROJETO_ARTEFATOS ou --artefatos) "
                "para rodar com fixtures."
            )


def validar_entradas_avaliacao(
    catalogo: pd.DataFrame,
    consultas: pd.DataFrame,
    popularidade: pd.DataFrame,
    resultados: pd.DataFrame,
    *,
    nome_metodo: str = "",
) -> None:
    """Valida esquemas e invariantes relacionais das tabelas de entrada.

    Além dos esquemas de ``src.contratos``, garante que:
    - todo ``query_id`` em ``resultados`` existe em ``consultas``;
    - não há ``parent_asin`` repetido dentro da mesma consulta;
    - não há ``posicao`` repetida dentro da mesma consulta;
    - todo ``parent_asin`` em ``resultados``, ``consultas`` e ``popularidade``
      consta em ``catalogo``.
    """
    validar_dataframe(catalogo, "catalogo")
    validar_dataframe(consultas, "consultas")
    validar_dataframe(popularidade, "popularidade")
    validar_dataframe(resultados, "resultados")

    rotulo = f" do método {nome_metodo!r}" if nome_metodo else ""
    asins_catalogo = set(catalogo["parent_asin"].astype(str))
    ids_consultas = set(consultas["query_id"].astype(str))

    erros: list[str] = []

    asins_cons_fora = set(consultas["parent_asin"].astype(str)) - asins_catalogo
    if asins_cons_fora:
        erros.append(
            f"Consultas contêm {len(asins_cons_fora)} parent_asin ausente(s) "
            f"do catálogo: {_amostra_exemplos(asins_cons_fora)}."
        )

    asins_pop_fora = set(popularidade["parent_asin"].astype(str)) - asins_catalogo
    if asins_pop_fora:
        erros.append(
            f"Popularidade contém {len(asins_pop_fora)} parent_asin ausente(s) "
            f"do catálogo: {_amostra_exemplos(asins_pop_fora)}."
        )

    if not resultados.empty:
        qids_res = set(resultados["query_id"].astype(str))
        qids_desconhecidos = qids_res - ids_consultas
        if qids_desconhecidos:
            erros.append(
                f"Resultados{rotulo} contêm {len(qids_desconhecidos)} query_id(s) "
                f"que não existem no split: {_amostra_exemplos(qids_desconhecidos)}."
            )

        asins_res_fora = set(resultados["parent_asin"].astype(str)) - asins_catalogo
        if asins_res_fora:
            erros.append(
                f"Resultados{rotulo} contêm {len(asins_res_fora)} parent_asin "
                f"ausente(s) do catálogo: {_amostra_exemplos(asins_res_fora)}."
            )

        dup_asin = resultados.duplicated(subset=["query_id", "parent_asin"], keep=False)
        if dup_asin.any():
            pares = {
                f"({r.query_id}, {r.parent_asin})"
                for r in resultados.loc[dup_asin, ["query_id", "parent_asin"]].itertuples(
                    index=False
                )
            }
            erros.append(
                f"Resultados{rotulo} possuem parent_asin repetido na mesma consulta "
                f"({len(pares)} par(es)): {_amostra_exemplos(pares)}."
            )

        dup_pos = resultados.duplicated(subset=["query_id", "posicao"], keep=False)
        if dup_pos.any():
            pares = {
                f"({r.query_id}, pos={r.posicao})"
                for r in resultados.loc[dup_pos, ["query_id", "posicao"]].itertuples(
                    index=False
                )
            }
            erros.append(
                f"Resultados{rotulo} possuem posicao repetida na mesma consulta "
                f"({len(pares)} par(es)): {_amostra_exemplos(pares)}."
            )

    if erros:
        detalhes = "\n- ".join(erros)
        raise ErroContrato(f"Falha na validação de entrada da avaliação:\n- {detalhes}")


def calcular_novidade_por_item(
    catalogo: pd.DataFrame,
    popularidade: pd.DataFrame,
) -> dict[str, float]:
    """Calcula a auto-informação (novidade) de cada item do catálogo.

    Usa suavização de Laplace (add-1) sobre as contagens de treino:
        p(i) = (n_i + 1) / (T + N)
        novidade(i) = -log2(p(i))

    onde ``n_i`` é ``n_treino`` em ``popularidade`` (ou 0 se o jogo não aparecer
    em ``popularidade``), ``N`` é o total de itens no catálogo e ``T = sum(n_i)``.
    """
    asins = catalogo["parent_asin"].astype(str).tolist()
    n_catalogo = len(asins)
    if n_catalogo == 0:
        return {}

    contagens_pop = dict(
        zip(
            popularidade["parent_asin"].astype(str),
            popularidade["n_treino"].astype(int),
        )
    )
    n_treino = np.array([contagens_pop.get(a, 0) for a in asins], dtype=np.float64)
    total_treino = float(n_treino.sum())

    probs = (n_treino + 1.0) / (total_treino + float(n_catalogo))
    novidades = -np.log2(probs)
    return dict(zip(asins, novidades.tolist()))


@dataclass(frozen=True)
class IndiceDiversidadeTFIDF:
    """Vetores TF-IDF normalizados (L2) do catálogo para calcular ILD sem matriz NxN.

    Para uma lista L de m >= 2 itens com vetores TF-IDF v_1, ..., v_m:
        s = sum(v_a)
        ||s||^2 = sum(||v_a||^2) + 2 * sum_{a < b} (v_a . v_b)
        ILD(L) = 1 - (||s||^2 - sum(||v_a||^2)) / (m * (m - 1))

    Essa identidade é exata e evita montar tanto a matriz item x item do catálogo
    quanto matrizes m x m por consulta.
    """

    asin_para_idx: dict[str, int]
    matriz: sparse.csr_matrix
    normas_sq: np.ndarray

    @classmethod
    def a_partir_do_catalogo(cls, catalogo: pd.DataFrame) -> IndiceDiversidadeTFIDF:
        """Ajusta o vetorizador TF-IDF sobre ``catalogo['texto']``."""
        asins = catalogo["parent_asin"].astype(str).tolist()
        textos = catalogo["texto"].fillna("").astype(str).tolist()
        asin_para_idx = {asin: i for i, asin in enumerate(asins)}

        if not asins:
            vazia = sparse.csr_matrix((0, 0), dtype=np.float64)
            return cls(asin_para_idx={}, matriz=vazia, normas_sq=np.empty(0, dtype=np.float64))

        vetorizador = TfidfVectorizer(
            stop_words="english",
            norm="l2",
            dtype=np.float64,
        )
        try:
            matriz = vetorizador.fit_transform(textos).tocsr()
        except ValueError:
            # Fallback para catálogos mínimos cujos textos contenham só stopwords em inglês
            try:
                vetorizador_fallback = TfidfVectorizer(
                    stop_words=None,
                    token_pattern=r"(?u)\b\w+\b",
                    norm="l2",
                    dtype=np.float64,
                )
                matriz = vetorizador_fallback.fit_transform(textos).tocsr()
            except ValueError:
                matriz = sparse.csr_matrix((len(asins), 1), dtype=np.float64)

        normas_sq = np.asarray(matriz.multiply(matriz).sum(axis=1), dtype=np.float64).ravel()
        return cls(asin_para_idx=asin_para_idx, matriz=matriz, normas_sq=normas_sq)

    def calcular_ild_por_consulta(
        self,
        q_idx: np.ndarray,
        item_idx: np.ndarray,
        n_consultas: int,
        *,
        tamanho_lote: int = TAMANHO_LOTE_ILD,
    ) -> np.ndarray:
        """Calcula a diversidade intralista (ILD) para cada consulta em lotes.

        Parâmetros
        ----------
        q_idx:
            Índices de consulta ``0 .. n_consultas - 1`` (já filtrados para ``posicao <= K``).
        item_idx:
            Índices de item no catálogo correspondentes a cada entrada de ``q_idx``.
        n_consultas:
            Total de consultas do split (consultas com 0 ou 1 item recebem 0.0).
        """
        ild = np.zeros(n_consultas, dtype=np.float64)
        if n_consultas == 0 or len(q_idx) == 0:
            return ild

        contagens = np.bincount(q_idx, minlength=n_consultas)
        soma_normas_indiv = np.bincount(
            q_idx,
            weights=self.normas_sq[item_idx],
            minlength=n_consultas,
        )

        # Só calcula soma de vetores para consultas com pelo menos 2 itens
        elegiveis = contagens >= 2
        if not np.any(elegiveis):
            return ild

        mask_entradas = elegiveis[q_idx]
        q_elig = q_idx[mask_entradas]
        item_elig = item_idx[mask_entradas]

        # Garante agrupamento contíguo por consulta para fatiar em lotes rápidos
        if len(q_elig) > 1 and np.any(q_elig[1:] < q_elig[:-1]):
            ordem = np.argsort(q_elig, kind="mergesort")
            q_elig = q_elig[ordem]
            item_elig = item_elig[ordem]

        n_itens = self.matriz.shape[0]

        for inicio in range(0, n_consultas, tamanho_lote):
            fim = min(inicio + tamanho_lote, n_consultas)
            pos_ini = int(np.searchsorted(q_elig, inicio, side="left"))
            pos_fim = int(np.searchsorted(q_elig, fim, side="left"))
            if pos_ini == pos_fim:
                continue

            linhas_lote = q_elig[pos_ini:pos_fim] - inicio
            cols_lote = item_elig[pos_ini:pos_fim]
            tam_lote = fim - inicio

            indicadora = sparse.csr_matrix(
                (np.ones(len(linhas_lote), dtype=np.float64), (linhas_lote, cols_lote)),
                shape=(tam_lote, n_itens),
            )
            soma_vetores = indicadora @ self.matriz
            soma_normas_sq = np.asarray(
                soma_vetores.multiply(soma_vetores).sum(axis=1),
                dtype=np.float64,
            ).ravel()

            m_lote = contagens[inicio:fim]
            validas = m_lote >= 2
            m_val = m_lote[validas].astype(np.float64)
            numerador = soma_normas_sq[validas] - soma_normas_indiv[inicio:fim][validas]
            sim_media = numerador / (m_val * (m_val - 1.0))

            ild_lote = np.zeros(tam_lote, dtype=np.float64)
            ild_lote[validas] = np.clip(1.0 - sim_media, 0.0, 1.0)
            ild[inicio:fim] = ild_lote

        return ild


def bootstrap_ic_matriz(
    matriz: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP_PADRAO,
    nivel: float = 0.95,
    seed: int = SEED_PADRAO,
    bloco: int = BLOCO_BOOTSTRAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula IC percentil por bootstrap para todas as colunas de ``matriz``.

    ``matriz`` tem shape ``(n_consultas, n_series)``. Todas as colunas usam as
    mesmas reamostras de consultas com reposição (bootstrap pareado por consulta),
    processadas em blocos para manter o consumo de memória baixo.
    """
    arr = np.asarray(matriz, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Esperada matriz 2D no bootstrap, recebido ndim={arr.ndim}.")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap deve ser >= 1.")
    if not (0.0 < nivel < 1.0):
        raise ValueError("nivel de confiança deve estar entre 0 e 1.")

    n, n_cols = arr.shape
    if n == 0:
        nans = np.full(n_cols, np.nan, dtype=np.float64)
        return nans, nans.copy()
    if n == 1:
        unico = arr[0].copy()
        return unico, unico.copy()

    rng = np.random.default_rng(seed)
    medias = np.empty((n_bootstrap, n_cols), dtype=np.float64)

    inicio = 0
    while inicio < n_bootstrap:
        tam = min(bloco, n_bootstrap - inicio)
        pesos = np.empty((tam, n), dtype=np.float64)
        for i in range(tam):
            indices = rng.integers(0, n, size=n)
            pesos[i] = np.bincount(indices, minlength=n)
        medias[inicio : inicio + tam] = (pesos @ arr) / float(n)
        inicio += tam

    alfa = (1.0 - nivel) / 2.0
    limites = np.percentile(medias, [100.0 * alfa, 100.0 * (1.0 - alfa)], axis=0)
    return limites[0], limites[1]


def bootstrap_ic(
    valores: np.ndarray,
    *,
    n_bootstrap: int = N_BOOTSTRAP_PADRAO,
    nivel: float = 0.95,
    seed: int = SEED_PADRAO,
) -> tuple[float | None, float | None]:
    """Atalho 1D para o IC por bootstrap de uma única série por consulta."""
    arr = np.asarray(valores, dtype=np.float64).ravel()
    if arr.size == 0:
        return None, None
    inf, sup = bootstrap_ic_matriz(
        arr[:, np.newaxis],
        n_bootstrap=n_bootstrap,
        nivel=nivel,
        seed=seed,
    )
    return float(inf[0]), float(sup[0])


def _mascaras_segmentos(consultas: pd.DataFrame) -> dict[str, np.ndarray]:
    """Retorna a máscara booleana de cada segmento sobre ``consultas``."""
    n = len(consultas)
    item_novo = consultas["item_novo"].to_numpy(dtype=bool)
    cita_titulo = consultas["cita_titulo"].to_numpy(dtype=bool)
    return {
        "todos": np.ones(n, dtype=bool),
        "item_conhecido": ~item_novo,
        "item_novo": item_novo,
        "com_titulo": cita_titulo,
        "sem_titulo": ~cita_titulo,
    }


def avaliar_metodo(
    metodo: str,
    split: str,
    catalogo: pd.DataFrame,
    consultas: pd.DataFrame,
    popularidade: pd.DataFrame,
    resultados: pd.DataFrame,
    *,
    ks: tuple[int, ...] = config.KS_AVALIACAO,
    n_bootstrap: int = N_BOOTSTRAP_PADRAO,
    seed: int = SEED_PADRAO,
    indice_tfidf: IndiceDiversidadeTFIDF | None = None,
    novidade_por_item: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Avalia um método sobre um split e retorna a tabela no esquema ``metricas``."""
    validar_entradas_avaliacao(
        catalogo,
        consultas,
        popularidade,
        resultados,
        nome_metodo=metodo,
    )

    ks_ordenados = tuple(sorted(set(int(k) for k in ks)))
    if not ks_ordenados or ks_ordenados[0] < 1:
        raise ValueError(f"Lista de K inválida: {ks!r}.")

    # Ordena consultas por query_id para o bootstrap ser invariante à ordem do arquivo
    cons_ord = consultas.sort_values("query_id", kind="mergesort").reset_index(drop=True)
    n_consultas = len(cons_ord)
    n_catalogo = len(catalogo)

    if indice_tfidf is None:
        indice_tfidf = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo)
    if novidade_por_item is None:
        novidade_por_item = calcular_novidade_por_item(catalogo, popularidade)

    qid_para_idx = {
        str(qid): i for i, qid in enumerate(cons_ord["query_id"].astype(str))
    }
    asin_para_idx = indice_tfidf.asin_para_idx
    alvo_idx = np.array(
        [asin_para_idx[str(a)] for a in cons_ord["parent_asin"].astype(str)],
        dtype=np.int32,
    )

    novidade_arr = np.zeros(n_catalogo, dtype=np.float64)
    for asin, idx in asin_para_idx.items():
        novidade_arr[idx] = novidade_por_item.get(asin, 0.0)

    if resultados.empty:
        q_idx_all = np.empty(0, dtype=np.int32)
        item_idx_all = np.empty(0, dtype=np.int32)
        pos_all = np.empty(0, dtype=np.int32)
    else:
        q_idx_all = np.fromiter(
            (qid_para_idx[str(q)] for q in resultados["query_id"].astype(str)),
            dtype=np.int32,
            count=len(resultados),
        )
        item_idx_all = np.fromiter(
            (asin_para_idx[str(a)] for a in resultados["parent_asin"].astype(str)),
            dtype=np.int32,
            count=len(resultados),
        )
        pos_all = resultados["posicao"].to_numpy(dtype=np.int32)

        # Ordena por (consulta, posicao) uma única vez
        ordem = np.lexsort((pos_all, q_idx_all))
        q_idx_all = q_idx_all[ordem]
        item_idx_all = item_idx_all[ordem]
        pos_all = pos_all[ordem]

    # Posição do item relevante em cada consulta (0 = não encontrado)
    pos_alvo = np.zeros(n_consultas, dtype=np.int32)
    if len(q_idx_all) > 0:
        acertos = item_idx_all == alvo_idx[q_idx_all]
        if np.any(acertos):
            pos_alvo[q_idx_all[acertos]] = pos_all[acertos]

    # Pré-calcula todas as métricas por consulta e entradas por K
    series_por_consulta: dict[tuple[str, int], np.ndarray] = {}
    entradas_por_k: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for k in ks_ordenados:
        acertou_k = (pos_alvo > 0) & (pos_alvo <= k)
        pos_f = pos_alvo.astype(np.float64)
        pos_segura = np.where(acertou_k, pos_f, 1.0)

        recall_k = acertou_k.astype(np.float64)
        ndcg_k = np.where(acertou_k, 1.0 / np.log2(pos_segura + 1.0), 0.0)
        mrr_k = np.where(acertou_k, 1.0 / pos_segura, 0.0)

        mask_k = pos_all <= k
        q_k = q_idx_all[mask_k]
        item_k = item_idx_all[mask_k]
        entradas_por_k[k] = (q_k, item_k)

        if len(q_k) > 0:
            contagens_k = np.bincount(q_k, minlength=n_consultas)
            soma_nov_k = np.bincount(
                q_k,
                weights=novidade_arr[item_k],
                minlength=n_consultas,
            )
            novidade_k = np.where(
                contagens_k > 0,
                soma_nov_k / np.maximum(contagens_k, 1),
                0.0,
            )
        else:
            novidade_k = np.zeros(n_consultas, dtype=np.float64)

        diversidade_k = indice_tfidf.calcular_ild_por_consulta(q_k, item_k, n_consultas)

        series_por_consulta[("recall", k)] = recall_k
        series_por_consulta[("ndcg", k)] = ndcg_k
        series_por_consulta[("mrr", k)] = mrr_k
        series_por_consulta[("novidade", k)] = novidade_k
        series_por_consulta[("diversidade", k)] = diversidade_k

    # Monta a tabela final agregando por segmento + bootstrap pareado por consulta
    chaves_consulta = [
        (metrica, k) for metrica in METRICAS_POR_CONSULTA for k in ks_ordenados
    ]
    mascaras = _mascaras_segmentos(cons_ord)
    linhas: list[dict[str, object]] = []

    for idx_seg, segmento in enumerate(SEGMENTOS):
        mask_seg = mascaras[segmento]
        n_seg = int(mask_seg.sum())

        if n_seg > 0:
            matriz_seg = np.column_stack(
                [series_por_consulta[chave][mask_seg] for chave in chaves_consulta]
            )
            medias_seg = matriz_seg.mean(axis=0)
            ic_infs, ic_sups = bootstrap_ic_matriz(
                matriz_seg,
                n_bootstrap=n_bootstrap,
                seed=seed + idx_seg,
            )
        else:
            medias_seg = np.zeros(len(chaves_consulta), dtype=np.float64)
            ic_infs = np.full(len(chaves_consulta), np.nan, dtype=np.float64)
            ic_sups = np.full(len(chaves_consulta), np.nan, dtype=np.float64)

        for col_i, (metrica, k) in enumerate(chaves_consulta):
            ic_inf_val = None if np.isnan(ic_infs[col_i]) else float(ic_infs[col_i])
            ic_sup_val = None if np.isnan(ic_sups[col_i]) else float(ic_sups[col_i])
            linhas.append(
                {
                    "metodo": metodo,
                    "split": split,
                    "segmento": segmento,
                    "metrica": metrica,
                    "k": int(k),
                    "valor": float(medias_seg[col_i]),
                    "n_consultas": n_seg,
                    "ic_inf": ic_inf_val,
                    "ic_sup": ic_sup_val,
                }
            )

        # Cobertura do catálogo (métrica agregada da lista; IC nulo)
        for k in ks_ordenados:
            q_k, item_k = entradas_por_k[k]
            if n_seg > 0 and n_catalogo > 0 and len(q_k) > 0:
                itens_seg = item_k[mask_seg[q_k]]
                cobertura = float(len(np.unique(itens_seg))) / float(n_catalogo)
            else:
                cobertura = 0.0

            linhas.append(
                {
                    "metodo": metodo,
                    "split": split,
                    "segmento": segmento,
                    "metrica": "cobertura",
                    "k": int(k),
                    "valor": cobertura,
                    "n_consultas": n_seg,
                    "ic_inf": None,
                    "ic_sup": None,
                }
            )

    df_metricas = pd.DataFrame(linhas)
    df_metricas["k"] = df_metricas["k"].astype("int64")
    df_metricas["n_consultas"] = df_metricas["n_consultas"].astype("int64")
    df_metricas["valor"] = df_metricas["valor"].astype("float64")
    df_metricas["ic_inf"] = df_metricas["ic_inf"].astype("float64")
    df_metricas["ic_sup"] = df_metricas["ic_sup"].astype("float64")
    df_metricas = df_metricas.sort_values(
        by=["metodo", "split", "segmento", "metrica", "k"],
        kind="mergesort",
    ).reset_index(drop=True)

    validar_dataframe(df_metricas, "metricas")
    return df_metricas
