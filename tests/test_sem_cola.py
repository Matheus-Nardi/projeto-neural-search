"""Testes do modo 'sem cola' (T09), usando só dados sintéticos em pasta temporária."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.avaliacao.avaliar import avaliar_split
from src.avaliacao.sem_cola import (
    conferir_antes,
    executar_sem_cola,
    medir_mencoes_parciais,
    remover_titulo,
)
from src.busca.gerar_resultados import gerar_resultados
from src.contratos import validar_parquet
from src.dados.texto import consulta_cita_titulo


@pytest.mark.parametrize(
    ("texto", "titulo", "esperado"),
    [
        # Maiúsculas e sufixo de plataforma
        ("I spent 100 hours in ELDEN RING and loved it.", "Elden Ring (PS5)", "I spent 100 hours in and loved it."),
        # Pontuação no título e no texto preservando o resto
        ("Played Grand Theft Auto: San Andreas, great game!", "Grand Theft Auto: San Andreas - PlayStation 2", "Played, great game!"),
        # Apóstrofo (com e sem no texto)
        ("I enjoyed Assassin's Creed: Brotherhood on weekends.", "Assassin's Creed: Brotherhood (Xbox 360)", "I enjoyed on weekends."),
        ("Honestly assassins creed brotherhood still holds up!", "Assassin's Creed: Brotherhood - Xbox 360", "Honestly still holds up!"),
        # Repetição do título
        ("Elden Ring is great. ELDEN RING changed RPGs!", "Elden Ring (PS5)", "is great. changed RPGs!"),
        # Fronteira de palavra ("Gun" não apaga "begun")
        ("I had barely begun playing Gun yesterday.", "Gun - PC", "I had barely begun playing yesterday."),
        # Só o título -> vazio
        ("Stardew Valley", "Stardew Valley - Nintendo Switch [Digital Code]", ""),
    ],
)
def test_remover_titulo_remove_ocorrencias(texto: str, titulo: str, esperado: str) -> None:
    assert consulta_cita_titulo(texto, titulo)
    res = remover_titulo(texto, titulo)
    assert res == esperado
    assert not consulta_cita_titulo(res, titulo)


@pytest.mark.parametrize(
    ("texto", "titulo"),
    [
        # Título ausente (texto original deve permanecer idêntico, inclusive espaços)
        ("Great combat,   responsive controls, and awesome soundtrack!", "Elden Ring (PS5)"),
        # Substring dentro de outra palavra
        ("I had barely begun the campaign when I fell in love.", "Gun - PC"),
        # Menção parcial (não satisfaz cita_titulo da T01)
        ("Loved Fallout and its huge wasteland exploration.", "Fallout 4 - PlayStation 4"),
        # Título vazio
        ("Any text stays untouched.", ""),
    ],
)
def test_remover_titulo_nao_muda_texto_sem_titulo(texto: str, titulo: str) -> None:
    assert not consulta_cita_titulo(texto, titulo)
    assert remover_titulo(texto, titulo) == texto


def test_medir_mencoes_parciais() -> None:
    titulos = {
        "G1": "Metroid Prime",
        "G2": "The Great Ace Attorney Chronicles - Nintendo Switch",
        "G3": "Elden Ring - PlayStation 4",
        "G4": "Stardew Valley - Nintendo Switch",
    }
    antes = pd.DataFrame({
        "query_id": ["q1", "q2", "q3", "q4"],
        "parent_asin": ["G1", "G2", "G3", "G4"],
        "texto": [
            "Metroid Prime is my favorite in the Metroid series.",
            "The Great Ace Attorney Chronicles brings Ace Attorney back.",
            "Elden Ring (ER) is unforgettable.",
            "Stardew Valley has cozy farming.",
        ],
    })
    depois = antes.copy()
    depois["texto"] = [remover_titulo(t, titulos[a]) for t, a in zip(antes["texto"], antes["parent_asin"])]

    mp = medir_mencoes_parciais(antes, depois, titulos)
    assert mp["com_palavra_significativa"] == 2
    assert mp["com_bigrama_titulo"] == 1
    assert mp["com_sigla_titulo"] == 1
    assert mp["com_alguma_mencao_parcial"] == 3


def test_conferir_antes_relata_divergencia() -> None:
    of = pd.DataFrame({"query_id": ["q1", "q1"], "parent_asin": ["J1", "J2"], "posicao": [1, 2], "score": [0.9, 0.5]})
    div = pd.DataFrame({"query_id": ["q1", "q1"], "parent_asin": ["J2", "J1"], "posicao": [1, 2], "score": [0.8, 0.4]})
    conf = conferir_antes("tfidf", of, div)
    assert conf["ranking_identico"] is False
    assert conf["scores_compativeis"] is False


def test_executar_sem_cola_fluxo_completo(tmp_path: Path) -> None:
    catalogo = pd.DataFrame({
        "parent_asin": ["J1", "J2", "J3", "J4", "J5"],
        "titulo": ["Zephyr Chronicles - PS5", "Quantum Drift (PC)", "Nebula Tactics [Download]", "Crimson Blade", "Frostborn Kingdom"],
        "texto": [
            "Zephyr Chronicles action adventure stealth",
            "Quantum Drift racing cars circuits turbo",
            "Nebula Tactics space fleet turn strategy",
            "Crimson Blade samurai katana duel combat",
            "Frostborn Kingdom winter village builder snow",
        ],
        "imagem": [None] * 5, "preco": [29.99] * 5,
        "nota_media_treino": [4.5, 4.2, 4.7, 4.4, None],
        "n_reviews_treino": [100, 80, 60, 40, 0],
    })
    popularidade = pd.DataFrame({"parent_asin": ["J1", "J2", "J3", "J4"], "n_treino": [100, 80, 60, 40], "posicao": [1, 2, 3, 4]})
    consultas_val = pd.DataFrame({
        "query_id": ["val_00000", "val_00001", "val_00002", "val_00003"],
        "texto": [
            "Zephyr Chronicles is super enjoyable and entertaining for everyone at home.",
            "Quantum Drift delivered hours of pure entertainment over the whole weekend.",
            "Awesome samurai katana duel combat with sharp parries and intense boss fights.",
            "Relaxing winter village builder in deep snow with cozy resource management.",
        ],
        "parent_asin": ["J1", "J2", "J4", "J5"],
        "nota": [5, 5, 5, 4],
        "timestamp": [config.TS_FIM_TREINO + i * 1000 for i in range(4)],
        "item_novo": [False, False, False, True],
        "cita_titulo": [True, True, False, False],
    })

    # Não cria consultas_test.parquet: garante que o script nunca lê o teste
    catalogo.to_parquet(tmp_path / "catalogo.parquet", index=False)
    popularidade.to_parquet(tmp_path / "popularidade.parquet", index=False)
    consultas_val.to_parquet(tmp_path / "consultas_val.parquet", index=False)
    for m in ("popularidade", "tfidf", "bm25"):
        gerar_resultados(m, "val", dir_artefatos=tmp_path, k=5)
    avaliar_split("val", dir_artefatos=tmp_path, ks=(5, 10, 20, 100), n_bootstrap=30, seed=42)

    originais = [
        tmp_path / "consultas_val.parquet",
        tmp_path / "metricas.parquet",
        tmp_path / "resultados" / "popularidade_val.parquet",
        tmp_path / "resultados" / "tfidf_val.parquet",
        tmp_path / "resultados" / "bm25_val.parquet",
    ]
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in originais}

    resumo = executar_sem_cola(dir_artefatos=tmp_path, tamanho_lote=2, n_bootstrap=30, seed=42)

    # Nada fora de sem_cola/ pode ser modificado
    for p, h in hashes.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h

    # Conferência do "antes" bate e popularidade não muda
    for m in ("popularidade", "tfidf", "bm25"):
        assert resumo["conferencia_antes"][m]["ranking_identico"] is True
        assert resumo["conferencia_antes"][m]["metricas_batem_oficial"] is True

    comp = pd.DataFrame(resumo["comparacao_metodos"])
    assert (comp[comp["metodo"] == "popularidade"]["diferenca"] == 0.0).all()
    for m in ("tfidf", "bm25"):
        r100 = comp[(comp["grupo"] == "afetadas") & (comp["metodo"] == m) & (comp["metrica"] == "recall") & (comp["k"] == 100)].iloc[0]
        assert r100["antes"] == pytest.approx(1.0)
        assert r100["depois"] == pytest.approx(0.0)

    # Exportações validam nos contratos
    exp = validar_parquet(tmp_path / "sem_cola" / "consultas_val_sem_cola.parquet", "consultas")
    assert list(exp["query_id"]) == list(consultas_val["query_id"])
    for m in ("popularidade", "tfidf", "bm25"):
        validar_parquet(tmp_path / "sem_cola" / "resultados" / f"{m}_val_sem_cola.parquet", "resultados")
