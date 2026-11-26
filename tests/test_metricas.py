"""Testes da tarefa T03 (métricas, validações, salvaguarda, bootstrap e CLI)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.avaliacao import (
    SEGMENTOS,
    TODAS_METRICAS,
    IndiceDiversidadeTFIDF,
    avaliar_metodo,
    avaliar_split,
    bootstrap_ic,
    calcular_novidade_por_item,
    validar_entradas_avaliacao,
)
from src.contratos import ErroContrato, validar_parquet
from tests.fixtures.gerar import gerar_todos


def _mini_cenario() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cria um cenário pequeno e totalmente calculável à mão.

    Catálogo com 6 jogos (IDs reais simulados, sem prefixo sintético):
    - J0: 100 reviews no treino (popular)
    - J1:  20 reviews no treino
    - J2:   5 reviews no treino
    - J3:   0 reviews no treino (AUSENTE de popularidade.parquet!)
    - J4:   0 reviews no treino (AUSENTE de popularidade.parquet!)
    - J5:  15 reviews no treino

    Consultas (4 consultas cobrindo todos os segmentos):
    - q1: alvo J0 (conhecido, cita título) -> acertará na posição 1
    - q2: alvo J1 (conhecido, sem título)  -> acertará na posição 3
    - q3: alvo J3 (item novo, sem título)  -> acertará na posição 6 (fora do top 5)
    - q4: alvo J4 (item novo, cita título) -> SEM RESULTADO (conta como 0)
    """
    catalogo = pd.DataFrame(
        {
            "parent_asin": ["J0", "J1", "J2", "J3", "J4", "J5"],
            "titulo": [
                "Dragon Quest",
                "Speed Racer",
                "Space Tactics",
                "Pixel Jump",
                "Dark Mansion",
                "Dragon Quest Deluxe",
            ],
            "texto": [
                "dragon sword magic castle",
                "car racing circuit drift",
                "spaceship galaxy fleet strategy",
                "jump platform pixel coin",
                "dark haunted ghost puzzle",
                "dragon sword magic castle",  # texto idêntico ao J0
            ],
            "imagem": [None] * 6,
            "preco": [29.99] * 6,
            "nota_media_treino": [4.5, 4.2, 4.0, None, None, 4.1],
            "n_reviews_treino": [100, 20, 5, 0, 0, 15],
        }
    )

    # J3 e J4 ficam propositalmente ausentes de popularidade.parquet (n_treino = 0)
    popularidade = pd.DataFrame(
        {
            "parent_asin": ["J0", "J1", "J5", "J2"],
            "n_treino": [100, 20, 15, 5],
            "posicao": [1, 2, 3, 4],
        }
    )

    texto_base = "X" * 110
    consultas = pd.DataFrame(
        {
            "query_id": ["q1", "q2", "q3", "q4"],
            "texto": [texto_base] * 4,
            "parent_asin": ["J0", "J1", "J3", "J4"],
            "nota": [5, 4, 5, 4],
            "timestamp": [config.TS_FIM_TREINO + i for i in range(4)],
            "item_novo": [False, False, True, True],
            "cita_titulo": [True, False, False, True],
        }
    )
    return catalogo, popularidade, consultas


def _pegar(
    df: pd.DataFrame,
    metrica: str,
    k: int,
    segmento: str = "todos",
) -> pd.Series:
    sub = df[
        (df["metrica"] == metrica)
        & (df["k"] == k)
        & (df["segmento"] == segmento)
    ]
    assert len(sub) == 1
    return sub.iloc[0]


def test_casos_calculados_a_mao_pos1_pos3_fora_topk_e_sem_resultado() -> None:
    catalogo, popularidade, consultas = _mini_cenario()

    # q1: J0 na pos 1, J5 na pos 2 (texto idêntico a J0 -> ILD@2 = 0.0!)
    # q2: J2 na pos 1, J4 na pos 2, J1 na pos 3 (todos textos disjuntos -> ILD@3 = 1.0!)
    # q3: 6 itens, com alvo J3 na pos 6 (fora do top 5, dentro do top 10)
    # q4: ausente dos resultados (consulta sem resultado -> conta como 0 no denominador!)
    linhas_res = [
        # q1
        ("q1", "J0", 1, 0.9),
        ("q1", "J5", 2, 0.8),
        # q2
        ("q2", "J2", 1, 0.9),
        ("q2", "J4", 2, 0.8),
        ("q2", "J1", 3, 0.7),
        # q3 (pos 6 é o alvo J3)
        ("q3", "J0", 1, 0.9),
        ("q3", "J1", 2, 0.8),
        ("q3", "J2", 3, 0.7),
        ("q3", "J4", 4, 0.6),
        ("q3", "J5", 5, 0.5),
        ("q3", "J3", 6, 0.4),
    ]
    resultados = pd.DataFrame(
        linhas_res, columns=["query_id", "parent_asin", "posicao", "score"]
    )

    df = avaliar_metodo(
        "teste_manual",
        "val",
        catalogo,
        consultas,
        popularidade,
        resultados,
        ks=(2, 5, 10),
        n_bootstrap=200,
        seed=42,
    )

    # --- K = 2 ---
    # q1: pos 1 -> Recall=1, NDCG=1, MRR=1
    # q2: pos 3 (>2) -> 0
    # q3: pos 6 (>2) -> 0
    # q4: sem resultado -> 0 (entra no denominador: 4 consultas!)
    assert _pegar(df, "recall", 2)["n_consultas"] == 4
    assert _pegar(df, "recall", 2)["valor"] == pytest.approx(1.0 / 4.0)
    assert _pegar(df, "ndcg", 2)["valor"] == pytest.approx(1.0 / 4.0)
    assert _pegar(df, "mrr", 2)["valor"] == pytest.approx(1.0 / 4.0)

    # --- K = 5 ---
    # q1: pos 1 -> Recall=1, NDCG=1/log2(2)=1.0, MRR=1/1=1.0
    # q2: pos 3 -> Recall=1, NDCG=1/log2(4)=0.5, MRR=1/3
    # q3: pos 6 (>5) -> 0
    # q4: sem resultado -> 0
    assert _pegar(df, "recall", 5)["valor"] == pytest.approx((1.0 + 1.0 + 0.0 + 0.0) / 4.0)
    assert _pegar(df, "ndcg", 5)["valor"] == pytest.approx((1.0 + 0.5 + 0.0 + 0.0) / 4.0)
    assert _pegar(df, "mrr", 5)["valor"] == pytest.approx((1.0 + 1.0 / 3.0 + 0.0 + 0.0) / 4.0)

    # --- K = 10 ---
    # q3 agora acerta na pos 6 -> Recall=1, NDCG=1/log2(7), MRR=1/6
    ndcg_q3 = 1.0 / math.log2(7.0)
    assert _pegar(df, "recall", 10)["valor"] == pytest.approx(3.0 / 4.0)
    assert _pegar(df, "ndcg", 10)["valor"] == pytest.approx((1.0 + 0.5 + ndcg_q3) / 4.0)
    assert _pegar(df, "mrr", 10)["valor"] == pytest.approx((1.0 + 1.0 / 3.0 + 1.0 / 6.0) / 4.0)

    # --- Cobertura ---
    # Em K=2: q1={J0, J5}, q2={J2, J4}, q3={J0, J1}, q4={} -> 5 itens únicos / 6
    lin_cob2 = _pegar(df, "cobertura", 2)
    assert lin_cob2["valor"] == pytest.approx(5.0 / 6.0)
    assert pd.isna(lin_cob2["ic_inf"]) and pd.isna(lin_cob2["ic_sup"])
    # Em K=10: aparece J3 também -> 6 / 6 = 1.0
    assert _pegar(df, "cobertura", 10)["valor"] == pytest.approx(1.0)

    # --- Novidade calculada à mão (com J3 e J4 ausentes de popularidade -> n_treino = 0) ---
    # T = 100 + 20 + 15 + 5 = 140, N = 6 -> denominador = 146
    nov = {
        "J0": -math.log2((100 + 1) / 146),
        "J1": -math.log2((20 + 1) / 146),
        "J2": -math.log2((5 + 1) / 146),
        "J3": -math.log2((0 + 1) / 146),
        "J4": -math.log2((0 + 1) / 146),
        "J5": -math.log2((15 + 1) / 146),
    }
    nov_calculada = calcular_novidade_por_item(catalogo, popularidade)
    for asin, esperado in nov.items():
        assert nov_calculada[asin] == pytest.approx(esperado, rel=1e-12)

    nov_q1_k2 = (nov["J0"] + nov["J5"]) / 2.0
    nov_q2_k2 = (nov["J2"] + nov["J4"]) / 2.0
    nov_q3_k2 = (nov["J0"] + nov["J1"]) / 2.0
    nov_q4_k2 = 0.0  # sem resultado -> 0, continua no denominador!
    assert _pegar(df, "novidade", 2)["valor"] == pytest.approx(
        (nov_q1_k2 + nov_q2_k2 + nov_q3_k2 + nov_q4_k2) / 4.0
    )

    # --- Diversidade intralista (ILD) calculada à mão ---
    # Em K=2:
    # q1 = [J0, J5] -> textos idênticos -> sim=1 -> ILD = 0.0
    # q2 = [J2, J4] -> textos disjuntos -> sim=0 -> ILD = 1.0
    # q3 = [J0, J1] -> textos disjuntos -> sim=0 -> ILD = 1.0
    # q4 = []       -> sem resultado    -> ILD = 0.0
    assert _pegar(df, "diversidade", 2)["valor"] == pytest.approx(
        (0.0 + 1.0 + 1.0 + 0.0) / 4.0
    )

    # Em K=5:
    # q1 = [J0, J5] -> ILD = 0.0
    # q2 = [J2, J4, J1] -> todos disjuntos -> ILD = 1.0
    # q3 = [J0, J1, J2, J4, J5] -> 10 pares; apenas (J0, J5) tem sim=1, outros 9 têm sim=0 -> ILD = 9/10 = 0.9
    # q4 = [] -> ILD = 0.0
    assert _pegar(df, "diversidade", 5)["valor"] == pytest.approx(
        (0.0 + 1.0 + 0.9 + 0.0) / 4.0
    )

    # --- Segmentos ---
    # item_conhecido = {q1, q2} -> em K=5, Recall = (1 + 1)/2 = 1.0, NDCG = (1 + 0.5)/2 = 0.75
    assert _pegar(df, "recall", 5, "item_conhecido")["n_consultas"] == 2
    assert _pegar(df, "recall", 5, "item_conhecido")["valor"] == pytest.approx(1.0)
    assert _pegar(df, "ndcg", 5, "item_conhecido")["valor"] == pytest.approx(0.75)

    # item_novo = {q3, q4} -> em K=5, Recall = 0.0; em K=10, Recall = 0.5
    assert _pegar(df, "recall", 5, "item_novo")["n_consultas"] == 2
    assert _pegar(df, "recall", 5, "item_novo")["valor"] == pytest.approx(0.0)
    assert _pegar(df, "recall", 10, "item_novo")["valor"] == pytest.approx(0.5)

    # com_titulo = {q1, q4} -> q1 acerta pos 1, q4 sem resultado -> Recall@5 = 0.5
    assert _pegar(df, "recall", 5, "com_titulo")["n_consultas"] == 2
    assert _pegar(df, "recall", 5, "com_titulo")["valor"] == pytest.approx(0.5)

    # sem_titulo = {q2, q3} -> em K=5 só q2 acerta -> Recall@5 = 0.5; em K=10 ambos acertam -> 1.0
    assert _pegar(df, "recall", 5, "sem_titulo")["valor"] == pytest.approx(0.5)
    assert _pegar(df, "recall", 10, "sem_titulo")["valor"] == pytest.approx(1.0)


def test_consulta_com_resultados_totalmente_vazios_e_segmento_vazio() -> None:
    catalogo, popularidade, consultas = _mini_cenario()
    # Todas as consultas como item conhecido -> segmento item_novo fica vazio (0 consultas)
    consultas = consultas.copy()
    consultas["item_novo"] = False

    resultados_vazios = pd.DataFrame(
        {
            "query_id": pd.Series(dtype="str"),
            "parent_asin": pd.Series(dtype="str"),
            "posicao": pd.Series(dtype="int64"),
            "score": pd.Series(dtype="float64"),
        }
    )

    df = avaliar_metodo(
        "vazio",
        "test",
        catalogo,
        consultas,
        popularidade,
        resultados_vazios,
        ks=(5, 10),
        n_bootstrap=100,
        seed=42,
    )

    # Nenhuma consulta sai do denominador em "todos", todas valem 0.0
    for metrica in TODAS_METRICAS:
        linha = _pegar(df, metrica, 5, "todos")
        assert linha["n_consultas"] == 4
        assert linha["valor"] == 0.0

    # Segmento vazio tem n_consultas=0, valor=0.0 e ICs nulos
    linha_vazia = _pegar(df, "recall", 5, "item_novo")
    assert linha_vazia["n_consultas"] == 0
    assert linha_vazia["valor"] == 0.0
    assert pd.isna(linha_vazia["ic_inf"]) and pd.isna(linha_vazia["ic_sup"])


def test_ild_vetorizada_bate_com_calculo_par_a_par_explicito(dir_fixtures: Path) -> None:
    catalogo = pd.read_parquet(dir_fixtures / "catalogo.parquet")
    consultas = pd.read_parquet(dir_fixtures / "consultas_val.parquet")
    resultados = pd.read_parquet(dir_fixtures / "resultados" / "bm25_val.parquet")

    indice = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo)

    # Referência direta com TfidfVectorizer + duplo loop par a par
    vet = TfidfVectorizer(stop_words="english", norm="l2", dtype=np.float64)
    mat_ref = vet.fit_transform(catalogo["texto"].tolist()).toarray()
    asin_idx = {a: i for i, a in enumerate(catalogo["parent_asin"].astype(str))}

    cons_ord = consultas.sort_values("query_id").reset_index(drop=True)
    qid_idx = {q: i for i, q in enumerate(cons_ord["query_id"].astype(str))}

    k = 10
    sub_k = resultados[resultados["posicao"] <= k]
    q_arr = np.array([qid_idx[q] for q in sub_k["query_id"].astype(str)], dtype=np.int32)
    i_arr = np.array([asin_idx[a] for a in sub_k["parent_asin"].astype(str)], dtype=np.int32)

    ild_rapida = indice.calcular_ild_por_consulta(
        q_arr, i_arr, len(cons_ord), tamanho_lote=7
    )

    ild_esperada = np.zeros(len(cons_ord), dtype=np.float64)
    for q_nome, grupo in sub_k.groupby("query_id"):
        idxs = [asin_idx[a] for a in grupo["parent_asin"].astype(str)]
        m = len(idxs)
        if m < 2:
            continue
        soma_dist = 0.0
        for a in range(m):
            for b in range(a + 1, m):
                sim = float(np.dot(mat_ref[idxs[a]], mat_ref[idxs[b]]))
                soma_dist += 1.0 - sim
        ild_esperada[qid_idx[str(q_nome)]] = soma_dist / (m * (m - 1) / 2.0)

    np.testing.assert_allclose(ild_rapida, ild_esperada, atol=1e-12)


def test_resultados_embaralhados_dao_mesmas_metricas() -> None:
    catalogo, popularidade, consultas = _mini_cenario()
    resultados = pd.DataFrame(
        [
            ("q2", "J1", 3, 0.7),
            ("q1", "J5", 2, 0.8),
            ("q2", "J2", 1, 0.9),
            ("q1", "J0", 1, 0.9),
            ("q2", "J4", 2, 0.8),
        ],
        columns=["query_id", "parent_asin", "posicao", "score"],
    )
    resultados_ordenados = resultados.sort_values(
        ["query_id", "posicao"]
    ).reset_index(drop=True)

    df_emb = avaliar_metodo(
        "m", "val", catalogo, consultas, popularidade, resultados, ks=(5,), n_bootstrap=100, seed=7
    )
    df_ord = avaliar_metodo(
        "m",
        "val",
        catalogo,
        consultas,
        popularidade,
        resultados_ordenados,
        ks=(5,),
        n_bootstrap=100,
        seed=7,
    )
    pd.testing.assert_frame_equal(df_emb, df_ord)


def test_validacao_recusa_parent_asin_repetido_na_mesma_consulta() -> None:
    catalogo, popularidade, consultas = _mini_cenario()
    resultados_dup_asin = pd.DataFrame(
        [
            ("q1", "J0", 1, 0.9),
            ("q1", "J0", 2, 0.8),  # mesmo parent_asin na mesma consulta
        ],
        columns=["query_id", "parent_asin", "posicao", "score"],
    )
    with pytest.raises(ErroContrato, match="parent_asin repetido"):
        validar_entradas_avaliacao(
            catalogo, consultas, popularidade, resultados_dup_asin, nome_metodo="bug"
        )


def test_validacao_recusa_posicao_repetida_na_mesma_consulta() -> None:
    catalogo, popularidade, consultas = _mini_cenario()
    resultados_dup_pos = pd.DataFrame(
        [
            ("q1", "J0", 1, 0.9),
            ("q1", "J1", 1, 0.8),  # mesma posicao na mesma consulta
        ],
        columns=["query_id", "parent_asin", "posicao", "score"],
    )
    with pytest.raises(ErroContrato, match="posicao repetida"):
        validar_entradas_avaliacao(
            catalogo, consultas, popularidade, resultados_dup_pos, nome_metodo="bug"
        )


def test_validacao_recusa_query_id_inexistente_no_split() -> None:
    catalogo, popularidade, consultas = _mini_cenario()
    resultados_qid_errado = pd.DataFrame(
        [
            ("q1", "J0", 1, 0.9),
            ("q_inexistente", "J1", 1, 0.8),
        ],
        columns=["query_id", "parent_asin", "posicao", "score"],
    )
    with pytest.raises(ErroContrato, match="não existem no split"):
        validar_entradas_avaliacao(
            catalogo, consultas, popularidade, resultados_qid_errado, nome_metodo="bug"
        )


def test_validacao_recusa_parent_asin_fora_do_catalogo() -> None:
    catalogo, popularidade, consultas = _mini_cenario()
    resultados_item_estranho = pd.DataFrame(
        [("q1", "ITEM_FORA", 1, 0.9)],
        columns=["query_id", "parent_asin", "posicao", "score"],
    )
    with pytest.raises(ErroContrato, match="ausente\\(s\\) do catálogo"):
        validar_entradas_avaliacao(
            catalogo, consultas, popularidade, resultados_item_estranho, nome_metodo="bug"
        )


def test_salvaguarda_recusa_ids_sinteticos_em_raiz_artefatos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simula um repositório principal isolado em tmp_path sem tocar no repo real
    pasta_oficial_falsa = tmp_path / "artefatos"
    gerar_todos(pasta_oficial_falsa, n_jogos=20, n_consultas=10)
    # Remove o metricas.parquet sintético para provar que nada é gravado após recusa
    (pasta_oficial_falsa / "metricas.parquet").unlink()

    monkeypatch.setattr(config, "RAIZ", tmp_path)

    with pytest.raises(ErroContrato, match="Salvaguarda acionada.*B00GAME"):
        avaliar_split("val", dir_artefatos=pasta_oficial_falsa)

    assert not (pasta_oficial_falsa / "metricas.parquet").exists()


def test_salvaguarda_permite_ids_reais_em_raiz_artefatos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pasta_oficial_falsa = tmp_path / "artefatos"
    (pasta_oficial_falsa / "resultados").mkdir(parents=True)

    catalogo, popularidade, consultas = _mini_cenario()
    resultados = pd.DataFrame(
        [("q1", "J0", 1, 0.9), ("q1", "J1", 2, 0.5)],
        columns=["query_id", "parent_asin", "posicao", "score"],
    )
    catalogo.to_parquet(pasta_oficial_falsa / "catalogo.parquet", index=False)
    popularidade.to_parquet(pasta_oficial_falsa / "popularidade.parquet", index=False)
    consultas.to_parquet(pasta_oficial_falsa / "consultas_val.parquet", index=False)
    resultados.to_parquet(
        pasta_oficial_falsa / "resultados" / "bm25_val.parquet", index=False
    )

    monkeypatch.setattr(config, "RAIZ", tmp_path)

    df = avaliar_split("val", dir_artefatos=pasta_oficial_falsa, n_bootstrap=50)
    assert (pasta_oficial_falsa / "metricas.parquet").exists()
    assert not df.empty


def test_bootstrap_deterministico_e_invariante_a_ordem_das_consultas(
    dir_fixtures: Path,
) -> None:
    catalogo = pd.read_parquet(dir_fixtures / "catalogo.parquet")
    popularidade = pd.read_parquet(dir_fixtures / "popularidade.parquet")
    consultas = pd.read_parquet(dir_fixtures / "consultas_val.parquet")
    resultados = pd.read_parquet(dir_fixtures / "resultados" / "bm25_val.parquet")

    df1 = avaliar_metodo(
        "bm25", "val", catalogo, consultas, popularidade, resultados, n_bootstrap=300, seed=42
    )
    df2 = avaliar_metodo(
        "bm25", "val", catalogo, consultas, popularidade, resultados, n_bootstrap=300, seed=42
    )
    pd.testing.assert_frame_equal(df1, df2)

    # Embaralhar as linhas de consultas não deve alterar os ICs
    consultas_emb = consultas.sample(frac=1.0, random_state=99).reset_index(drop=True)
    df3 = avaliar_metodo(
        "bm25",
        "val",
        catalogo,
        consultas_emb,
        popularidade,
        resultados,
        n_bootstrap=300,
        seed=42,
    )
    pd.testing.assert_frame_equal(df1, df3)

    # Propriedades básicas do IC
    com_ic = df1[df1["metrica"] != "cobertura"]
    assert com_ic["ic_inf"].notna().all()
    assert com_ic["ic_sup"].notna().all()
    assert (com_ic["ic_inf"] <= com_ic["ic_sup"] + 1e-12).all()

    inf_const, sup_const = bootstrap_ic(np.array([0.7, 0.7, 0.7, 0.7]), seed=42)
    assert inf_const == pytest.approx(0.7)
    assert sup_const == pytest.approx(0.7)


def test_cli_avaliar_sobre_fixtures_temporarios_e_mesclagem_de_splits(
    tmp_path: Path,
) -> None:
    pasta_temp = tmp_path / "fixtures_cli"
    gerar_todos(pasta_temp, n_jogos=50, n_consultas=20, seed=42)

    # Adiciona um método com underscore no nome para testar descoberta de nome
    res_bm25 = pd.read_parquet(pasta_temp / "resultados" / "bm25_val.parquet")
    res_bm25.to_parquet(pasta_temp / "resultados" / "hibrido_rrf_val.parquet", index=False)

    # Remove o metricas.parquet inventado pelos fixtures para garantir geração limpa
    (pasta_temp / "metricas.parquet").unlink()

    env = dict(os.environ)
    env["PROJETO_ARTEFATOS"] = str(pasta_temp)

    for split in ("val", "test"):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.avaliacao.avaliar",
                "--split",
                split,
                "--n-bootstrap",
                "200",
                "--seed",
                "42",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"split={split}" in proc.stdout

    df_salvo = validar_parquet(pasta_temp / "metricas.parquet", "metricas")
    assert set(df_salvo["split"]) == {"val", "test"}
    assert set(df_salvo.loc[df_salvo["split"] == "val", "metodo"]) == {
        "bm25",
        "hibrido_rrf",
        "popularidade",
    }
    assert set(df_salvo.loc[df_salvo["split"] == "test", "metodo"]) == {
        "bm25",
        "popularidade",
    }
    assert set(df_salvo["segmento"]) == set(SEGMENTOS)
    assert set(df_salvo["metrica"]) == set(TODAS_METRICAS)
    assert set(df_salvo["k"]) == set(config.KS_AVALIACAO)

    # Verifica que popularidade tem Recall=0 em item_novo (os itens novos têm n_treino=0,
    # ficam nas últimas posições 41..50 do ranking de popularidade dos fixtures, logo fora do top 20!)
    rec_pop_novo_k20 = df_salvo[
        (df_salvo["split"] == "val")
        & (df_salvo["metodo"] == "popularidade")
        & (df_salvo["segmento"] == "item_novo")
        & (df_salvo["metrica"] == "recall")
        & (df_salvo["k"] == 20)
    ]["valor"].iloc[0]
    assert rec_pop_novo_k20 == 0.0


def test_ild_escala_sem_matriz_item_x_item() -> None:
    """Confirma que o índice TF-IDF e o cálculo de ILD rodam rápido sem matriz NxN."""
    rng = np.random.default_rng(123)
    vocab = [f"termo{i}" for i in range(400)]
    n_itens = 1000
    textos = [
        " ".join(rng.choice(vocab, size=12, replace=False)) for _ in range(n_itens)
    ]
    catalogo = pd.DataFrame(
        {
            "parent_asin": [f"ITEM{i:05d}" for i in range(n_itens)],
            "titulo": [f"Jogo {i}" for i in range(n_itens)],
            "texto": textos,
            "imagem": [None] * n_itens,
            "preco": [19.99] * n_itens,
            "nota_media_treino": [4.0] * n_itens,
            "n_reviews_treino": [10] * n_itens,
        }
    )

    indice = IndiceDiversidadeTFIDF.a_partir_do_catalogo(catalogo)
    n_consultas = 200
    k = 100
    q_idx = np.repeat(np.arange(n_consultas, dtype=np.int32), k)
    item_idx = np.concatenate(
        [rng.choice(n_itens, size=k, replace=False) for _ in range(n_consultas)]
    ).astype(np.int32)

    ild = indice.calcular_ild_por_consulta(q_idx, item_idx, n_consultas, tamanho_lote=64)
    assert ild.shape == (n_consultas,)
    assert np.all((ild >= 0.0) & (ild <= 1.0))
    assert float(ild.mean()) > 0.5
