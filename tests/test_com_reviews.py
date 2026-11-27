"""Testes da T15 (catálogo aumentado com reviews do treino e avaliação na validação).

Usa apenas dados sintéticos pequenos em diretórios temporários (nunca escreve
em ``config.ARTEFATOS`` nem altera ``config.RAW``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.avaliacao.avaliar import avaliar_split
from src.avaliacao.com_reviews import (
    executar_experimento_com_reviews,
    verificar_consultas_contidas,
)
from src.busca.gerar_resultados import gerar_resultados
from src.contratos import validar_parquet
from src.dados.gerar import gerar_arquivos_base
from src.dados.gerar_com_reviews import gerar_catalogo_com_reviews


def _escrever_jsonl(caminho: Path, registros: list[dict]) -> None:
    with open(caminho, "w", encoding="utf-8") as arq:
        for reg in registros:
            arq.write(json.dumps(reg, ensure_ascii=False) + "\n")


def _review_longa(marcador: str, tamanho_min: int = 105) -> str:
    """Gera texto de review >= tamanho_min contendo um marcador fácil de checar."""
    base = f"{marcador} gameplay mechanics visuals soundtrack replayability adventure "
    while len(base) < tamanho_min:
        base += "details "
    return base.strip()


def _criar_meta_jogos(asins: list[str]) -> list[dict]:
    return [
        {
            "parent_asin": asin,
            "title": f"Game Title {asin}",
            "features": [f"Feature {asin}"],
            "description": [f"Base description for {asin}."],
            "price": "29.99",
            "images": [],
            "categories": ["Video Games", "PC", "Games"],
        }
        for asin in asins
    ]


def test_regras_de_dados_gerar_com_reviews(tmp_path: Path) -> None:
    """Cobre isolamento temporal, dedup, corte 100 chars, notas, cap/ordem e jogo sem review."""
    raw_dir = tmp_path / "raw"
    art_dir = tmp_path / "artefatos"
    raw_dir.mkdir()

    ts_treino = config.TS_FIM_TREINO - 10_000
    ts_val = config.TS_FIM_TREINO  # exatamente na fronteira -> validação, NUNCA entra
    ts_test = config.TS_FIM_VAL + 5_000

    # J1: testa limite (max_reviews=2), ordem mais recente, helpful_vote ignorado, HTML, todas as notas
    # J2: testa dedup (duplicata no treino + duplicata entre treino/val), corte 99 vs 100 chars, HTML >100 -> <100
    # J3: jogo sem review elegível (só review curta <100 chars no treino) -> inalterado
    # J4: jogo sem nenhuma review no treino (só validação/teste) -> inalterado
    _escrever_jsonl(raw_dir / "meta_Video_Games.jsonl", _criar_meta_jogos(["J1", "J2", "J3", "J4"]))

    rev_curta_99 = "x" * 99
    rev_exata_100 = "EXATA100 " + ("a" * 91)
    assert len(rev_curta_99) == 99
    assert len(rev_exata_100) == 100

    # Texto original tem >= 100 chars por causa do HTML, mas fica < 100 após limpar_html -> deve entrar
    rev_html_longa = "<div><p>" + ("<b>" * 15) + "HTMLVALIDA" + ("</b>" * 15) + "</p></div>"
    assert len(rev_html_longa) >= 100

    rev_duplicada = _review_longa("DUPLICADA_TREINO")

    reviews = [
        # --- J1: 4 reviews de treino elegíveis (notas 1, 2, 3, 5) + 1 de val + 1 de teste ---
        # Mais antiga com helpful_vote altíssimo -> NÃO deve vencer as mais recentes
        {
            "user_id": "u1", "parent_asin": "J1", "asin": "A1", "rating": 5.0,
            "timestamp": ts_treino - 4000, "helpful_vote": 9999,
            "text": _review_longa("ANTIGA_HELPFUL"),
        },
        # Segunda mais antiga (nota 3)
        {
            "user_id": "u2", "parent_asin": "J1", "asin": "A1", "rating": 3.0,
            "timestamp": ts_treino - 3000, "helpful_vote": 500,
            "text": _review_longa("SEGUNDA_ANTIGA"),
        },
        # Empate de timestamp mais recente entre u_b e u_a -> desempate por user_id ASC (u_a primeiro)
        {
            "user_id": "u_b", "parent_asin": "J1", "asin": "A1", "rating": 1.0,
            "timestamp": ts_treino - 1000, "helpful_vote": 0,
            "text": "<b>RECENTE_UB_NOTA1</b> " + _review_longa("CORPO_UB"),
        },
        {
            "user_id": "u_a", "parent_asin": "J1", "asin": "A1", "rating": 2.0,
            "timestamp": ts_treino - 1000, "helpful_vote": 0,
            "text": "<p>RECENTE_UA_NOTA2</p> " + _review_longa("CORPO_UA"),
        },
        # Validação (fronteira exata == TS_FIM_TREINO) e Teste -> NUNCA podem entrar
        {
            "user_id": "u_val", "parent_asin": "J1", "asin": "A1", "rating": 5.0,
            "timestamp": ts_val, "helpful_vote": 100,
            "text": _review_longa("VAZAMENTO_VAL_J1"),
        },
        {
            "user_id": "u_test", "parent_asin": "J1", "asin": "A1", "rating": 5.0,
            "timestamp": ts_test, "helpful_vote": 100,
            "text": _review_longa("VAZAMENTO_TEST_J1"),
        },
        # --- J2: duplicatas e corte exato de 100 chars ---
        {
            "user_id": "u_dup", "parent_asin": "J2", "asin": "A2", "rating": 4.0,
            "timestamp": ts_treino - 5000, "text": rev_duplicada,
        },
        # Cópia mais recente no treino (deve ser removida na dedup -> não entra duas vezes)
        {
            "user_id": "u_dup", "parent_asin": "J2", "asin": "A2", "rating": 5.0,
            "timestamp": ts_treino - 100, "text": rev_duplicada,
        },
        # Cópia na validação (dedup mantém a do treino)
        {
            "user_id": "u_dup", "parent_asin": "J2", "asin": "A2", "rating": 5.0,
            "timestamp": ts_val + 100, "text": rev_duplicada,
        },
        # Mesmo usuário e jogo, texto diferente -> fica
        {
            "user_id": "u_dup", "parent_asin": "J2", "asin": "A2", "rating": 1.0,
            "timestamp": ts_treino - 2000, "text": rev_exata_100,
        },
        # 99 chars -> rejeitada
        {
            "user_id": "u_curta", "parent_asin": "J2", "asin": "A2", "rating": 5.0,
            "timestamp": ts_treino - 50, "text": rev_curta_99,
        },
        # >= 100 chars no original com HTML -> entra e é limpa
        {
            "user_id": "u_html", "parent_asin": "J2", "asin": "A2", "rating": 2.0,
            "timestamp": ts_treino - 1500, "text": rev_html_longa,
        },
        # --- J3: apenas review curta no treino -> texto deve permanecer inalterado ---
        {
            "user_id": "u3", "parent_asin": "J3", "asin": "A3", "rating": 5.0,
            "timestamp": ts_treino - 500, "text": "Short review under 100 chars.",
        },
        # --- J4: apenas review na validação (item novo) -> texto deve permanecer inalterado ---
        {
            "user_id": "u4", "parent_asin": "J4", "asin": "A4", "rating": 5.0,
            "timestamp": ts_val + 500, "text": _review_longa("VAZAMENTO_VAL_J4"),
        },
        # --- Item fora do catálogo -> ignorado ---
        {
            "user_id": "u_fora", "parent_asin": "NAO_JOGO", "asin": "AX", "rating": 5.0,
            "timestamp": ts_treino - 500, "text": _review_longa("FORA_CATALOGO"),
        },
    ]
    _escrever_jsonl(raw_dir / "Video_Games.jsonl", reviews)

    # Gera arquivos base pela T01 oficial para garantir mesma referência de n_reviews_treino
    gerar_arquivos_base(dir_raw=raw_dir, dir_saida=art_dir, memory_limit="1GB")

    cat_orig = validar_parquet(art_dir / "catalogo.parquet", "catalogo")
    caminho, resumo = gerar_catalogo_com_reviews(
        dir_raw=raw_dir,
        dir_artefatos=art_dir,
        max_reviews=2,
        memory_limit="1GB",
    )

    assert caminho == (art_dir / "com_reviews" / "catalogo.parquet").resolve()
    cat_aum = validar_parquet(caminho, "catalogo")

    # Demais colunas não mudam
    cols_outras = [c for c in cat_orig.columns if c != "texto"]
    assert cat_orig[cols_outras].equals(cat_aum[cols_outras])

    orig_por_asin = dict(zip(cat_orig["parent_asin"], cat_orig["texto"]))
    aum_por_asin = dict(zip(cat_aum["parent_asin"], cat_aum["texto"]))

    # J1: só as 2 mais recentes (u_a depois u_b pelo desempate), sem HTML, sem val/test, sem antiga helpful
    t_j1 = aum_por_asin["J1"]
    assert t_j1.startswith(orig_por_asin["J1"] + " ")
    assert "RECENTE_UA_NOTA2" in t_j1
    assert "RECENTE_UB_NOTA1" in t_j1
    assert t_j1.index("RECENTE_UA_NOTA2") < t_j1.index("RECENTE_UB_NOTA1")
    assert "<b>" not in t_j1 and "<p>" not in t_j1
    assert "ANTIGA_HELPFUL" not in t_j1
    assert "SEGUNDA_ANTIGA" not in t_j1
    assert "VAZAMENTO_VAL_J1" not in t_j1
    assert "VAZAMENTO_TEST_J1" not in t_j1

    # J2: com max_reviews=2, as 2 mais recentes pós-dedup são rev_html_longa (-1500) e rev_exata_100 (-2000).
    # A duplicada manteve timestamp -5000 (NÃO -100!) e por isso fica fora do top 2; 99 chars foi rejeitada.
    t_j2 = aum_por_asin["J2"]
    assert "HTMLVALIDA" in t_j2 and "<div>" not in t_j2
    assert "EXATA100" in t_j2
    assert "DUPLICADA_TREINO" not in t_j2
    assert rev_curta_99 not in t_j2

    # J3 e J4: sem review elegível no treino -> texto exatamente igual ao original
    assert aum_por_asin["J3"] == orig_por_asin["J3"]
    assert aum_por_asin["J4"] == orig_por_asin["J4"]
    assert "VAZAMENTO_VAL_J4" not in aum_por_asin["J4"]

    # Conferências obrigatórias no resumo da geração
    assert resumo["contagens"]["treino_bate_com_catalogo"] is True
    assert resumo["temporal"]["maior_ts_menor_que_ts_fim_treino"] is True
    assert resumo["temporal"]["maior_timestamp_indexado"] < config.TS_FIM_TREINO
    assert resumo["jogos"]["jogos_com_reviews"] == 2
    assert resumo["jogos"]["jogos_sem_reviews"] == 2
    assert resumo["jogos"]["distribuicao_reviews_por_jogo"] == {"0": 2, "1": 0, "2": 2}

    # Conferência com max_reviews=10 em J2: duplicada entra exatamente 1 vez (não 2)
    dir_max10 = tmp_path / "out_max10"
    caminho10, _ = gerar_catalogo_com_reviews(
        dir_raw=raw_dir,
        dir_artefatos=art_dir,
        dir_saida=dir_max10,
        max_reviews=10,
        memory_limit="1GB",
    )
    cat10 = validar_parquet(caminho10, "catalogo")
    t_j2_10 = dict(zip(cat10["parent_asin"], cat10["texto"]))["J2"]
    assert t_j2_10.count("DUPLICADA_TREINO") == 1


def test_verificar_consultas_contidas_detecta_vazamento() -> None:
    """Confere detecção exata de consulta contida no item correto e em outro item."""
    catalogo = pd.DataFrame(
        {
            "parent_asin": ["G1", "G2", "G3"],
            "titulo": ["Game 1", "Game 2", "Game 3"],
            "texto": [
                "Game 1 base text. Unique review phrase alpha beta gamma delta inside target.",
                "Game 2 base text. Another review copied epsilon zeta eta theta from elsewhere.",
                "Game 3 completely unrelated catalog description without any matching text.",
            ],
            "imagem": [None, None, None],
            "preco": [10.0, 20.0, 30.0],
            "nota_media_treino": [4.5, 4.0, None],
            "n_reviews_treino": [5, 3, 0],
        }
    )
    consultas = pd.DataFrame(
        {
            "query_id": ["val_0", "val_1", "val_2"],
            "texto": [
                "Unique review phrase alpha beta gamma delta inside target.",
                "Another review copied epsilon zeta eta theta from elsewhere.",
                "Fresh validation query never indexed anywhere in the catalog.",
            ],
            "parent_asin": ["G1", "G3", "G3"],
            "nota": [5, 5, 4],
            "timestamp": [config.TS_FIM_TREINO + i * 1000 for i in range(3)],
            "item_novo": [False, True, True],
            "cita_titulo": [False, False, False],
        }
    )

    res = verificar_consultas_contidas(consultas, catalogo)
    assert res["contidas_item_correto"] == 1
    assert res["contidas_qualquer_item"] == 2
    assert res["exemplos_item_correto"][0]["query_id"] == "val_0"
    qids_qualquer = {ex["query_id"] for ex in res["exemplos_qualquer_item"]}
    assert qids_qualquer == {"val_0", "val_1"}


def test_executar_experimento_com_reviews_fluxo_completo(tmp_path: Path) -> None:
    """Fluxo ponta a ponta: só validação, nada fora de com_reviews/ alterado e ganho mensurável."""
    raw_dir = tmp_path / "raw"
    art_dir = tmp_path / "artefatos"
    raw_dir.mkdir()

    ts_treino = config.TS_FIM_TREINO - 50_000
    ts_val = config.TS_FIM_TREINO + 50_000

    _escrever_jsonl(
        raw_dir / "meta_Video_Games.jsonl",
        [
            {
                "parent_asin": "J1",
                "title": "Crimson Echoes",
                "features": ["Single player adventure"],
                "description": ["Classic action adventure title for home consoles."],
                "price": "19.99",
                "images": [],
                "categories": ["Video Games", "Games"],
            },
            {
                "parent_asin": "J2",
                "title": "Orbital Runners",
                "features": ["Arcade racing"],
                "description": ["Fast paced futuristic vehicle racing championship."],
                "price": "24.99",
                "images": [],
                "categories": ["Video Games", "Games"],
            },
            {
                "parent_asin": "J3",
                "title": "Meadow Builders",
                "features": ["City simulation"],
                "description": ["Peaceful town building simulation with farms and roads."],
                "price": "14.99",
                "images": [],
                "categories": ["Video Games", "Games"],
            },
            {
                "parent_asin": "J4",
                "title": "Glacier Tactics",
                "features": ["Turn based strategy"],
                "description": ["Tactical frozen expedition strategy with hex grid battles."],
                "price": "29.99",
                "images": [],
                "categories": ["Video Games", "Games"],
            },
        ],
    )

    # A review de treino de J1 menciona jargão dos jogadores ("soulslike bonfire parry") que não está na descrição.
    # Na validação, outro usuário pergunta sobre "soulslike bonfire parry" para J1 -> com reviews passa a achar J1!
    # J4 não tem reviews no treino (item_novo).
    reviews = [
        {
            "user_id": "tr_1", "parent_asin": "J1", "asin": "A1", "rating": 5.0,
            "timestamp": ts_treino,
            "text": (
                "Incredible soulslike bonfire parry bossfight mechanics with brutal stamina "
                "management and rewarding dungeon shortcuts throughout the entire campaign."
            ),
        },
        {
            "user_id": "tr_2", "parent_asin": "J2", "asin": "A2", "rating": 4.0,
            "timestamp": ts_treino + 100,
            "text": (
                "Super smooth turbo drift circuits and splitscreen multiplayer championship "
                "modes that keep weekend sessions exciting for hours on end."
            ),
        },
        {
            "user_id": "tr_3", "parent_asin": "J3", "asin": "A3", "rating": 5.0,
            "timestamp": ts_treino + 200,
            "text": (
                "Relaxing cozy harvesting crops livestock village economy management without "
                "any stressful timers or combat interruptions at all."
            ),
        },
        # Consultas de validação (nota >= 4, len >= 100)
        {
            "user_id": "va_1", "parent_asin": "J1", "asin": "A1", "rating": 5.0,
            "timestamp": ts_val,
            "text": (
                "Best soulslike bonfire parry bossfight challenge I played recently, brutal "
                "stamina control and clever dungeon shortcuts kept me hooked."
            ),
        },
        {
            "user_id": "va_2", "parent_asin": "J2", "asin": "A2", "rating": 5.0,
            "timestamp": ts_val + 1000,
            "text": (
                "Orbital Runners has great arcade racing tracks, responsive handling and "
                "awesome futuristic speed sensations in every single lap."
            ),
        },
        {
            "user_id": "va_3", "parent_asin": "J4", "asin": "A4", "rating": 5.0,
            "timestamp": ts_val + 2000,
            "text": (
                "Brilliant tactical frozen expedition strategy with deep hex grid battles "
                "and tough winter logistics on every mission."
            ),
        },
    ]
    _escrever_jsonl(raw_dir / "Video_Games.jsonl", reviews)

    gerar_arquivos_base(dir_raw=raw_dir, dir_saida=art_dir, memory_limit="1GB")
    # Remove consultas_test.parquet para garantir que T15 nunca lê o teste
    (art_dir / "consultas_test.parquet").unlink()

    for m in ("tfidf", "bm25"):
        gerar_resultados(m, "val", dir_artefatos=art_dir, k=4)
    avaliar_split("val", dir_artefatos=art_dir, ks=(5, 10, 20, 100), n_bootstrap=30, seed=42)

    originais = [
        art_dir / "catalogo.parquet",
        art_dir / "consultas_val.parquet",
        art_dir / "popularidade.parquet",
        art_dir / "metricas.parquet",
        art_dir / "resultados" / "tfidf_val.parquet",
        art_dir / "resultados" / "bm25_val.parquet",
    ]
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in originais}

    gerar_catalogo_com_reviews(
        dir_raw=raw_dir,
        dir_artefatos=art_dir,
        max_reviews=10,
        memory_limit="1GB",
    )
    resumo = executar_experimento_com_reviews(
        dir_artefatos=art_dir,
        amostra_conferencia=10,
        aquecimento_latencia=1,
        tamanho_lote=2,
        n_bootstrap=30,
        seed=42,
    )

    # Nada fora de com_reviews/ foi alterado
    for p, h in hashes.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h

    # Conferências obrigatórias passam
    cv = resumo["conferencias_vazamento"]
    assert cv["colunas_catalogo_inalteradas"] is True
    assert cv["temporal"]["isolamento_temporal_ok"] is True
    assert cv["treino_vs_catalogo"]["bate"] is True
    assert cv["consultas_contidas_aumentado"]["contidas_item_correto"] == 0
    assert cv["consultas_contidas_aumentado"]["contidas_qualquer_item"] == 0
    assert cv["cobertura_consultas_por_segmento"]["item_novo"]["alvo_com_review_indexada"] == 0
    assert cv["cobertura_consultas_por_segmento"]["item_conhecido"]["alvo_com_review_indexada"] == 2

    # Conferência do "sem reviews" reproduz exatamente os oficiais
    for m in ("tfidf", "bm25"):
        conf = resumo["conferencia_sem_reviews"][m]
        assert conf["ranking_identico"] is True
        assert conf["max_diff_score"] == pytest.approx(0.0)
        assert conf["metricas_batem_oficial"] is True

    # Com reviews deve recuperar J1 (antes não achava pelos termos da review)
    df_comp = pd.read_parquet(art_dir / "com_reviews" / "comparacao.parquet")
    assert (art_dir / "com_reviews" / "comparacao.csv").exists()
    assert (art_dir / "com_reviews" / "resumo.json").exists()
    assert len(df_comp) == 2 * 5 * 4  # 2 motores x 5 segmentos x 4 métricas
    for m in ("tfidf", "bm25"):
        validar_parquet(art_dir / "com_reviews" / "resultados" / f"{m}_val.parquet", "resultados")
        linha = df_comp[
            (df_comp["metodo"] == m)
            & (df_comp["segmento"] == "todos")
            & (df_comp["metrica"] == "recall")
            & (df_comp["k"] == 10)
        ].iloc[0]
        assert linha["com_reviews"] >= linha["sem_reviews"]
        assert linha["diferenca"] > 0.0
