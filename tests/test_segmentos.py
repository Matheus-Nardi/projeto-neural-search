"""Testes da reconstrução de segmentos de texto por jogo (T16).

Usa apenas dados sintéticos em diretórios temporários (nunca grava em
``config.ARTEFATOS`` nem altera ``config.RAW``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.dados.gerar import _montar_texto_catalogo, gerar_arquivos_base
from src.dados.gerar_com_reviews import gerar_catalogo_com_reviews
from src.dados.segmentos import (
    COLUNAS_SEGMENTOS,
    conferir_segmentos,
    extrair_partes_catalogo,
    gerar_segmentos,
)
from src.dados.texto import limpar_html


def _escrever_jsonl(caminho: Path, registros: list[dict]) -> None:
    with open(caminho, "w", encoding="utf-8") as arq:
        for reg in registros:
            arq.write(json.dumps(reg, ensure_ascii=False) + "\n")


def _review_texto(prefixo: str, tamanho_min: int = 110) -> str:
    base = f"{prefixo} open world exploration soundtrack combat quests "
    while len(base) < tamanho_min:
        base += "details "
    return base.strip()


def test_extrair_partes_catalogo_bate_com_montar_texto_e_omite_vazios() -> None:
    casos = [
        ("Fallout 4", ["<b>Open</b> world", "   ", "Crafting"], ["<p>RPG post-apocalíptico.</p>"]),
        ("Só Título", [], None),
        ("Sem Features", ["<br/>"], ["Descrição única"]),
        ("Sem Descrição", ["Feature 1", "Feature 2"], [""]),
        ("", [], []),
    ]
    for titulo, features, desc in casos:
        partes = extrair_partes_catalogo(titulo, features, desc)
        esperado = _montar_texto_catalogo(limpar_html(titulo), features, desc)
        assert " ".join(txt for _, txt in partes) == esperado
        assert all(txt != "" for _, txt in partes)


def test_gerar_segmentos_reconstrucao_completa_sem_reviews_e_sem_campos(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    art_dir = tmp_path / "artefatos"
    raw_dir.mkdir()

    ts_treino = config.TS_FIM_TREINO - 30_000
    ts_val = config.TS_FIM_TREINO + 1_000

    meta = [
        {
            "parent_asin": "J_COMPLETO",
            "title": "Fallout <b>Demo</b>",
            "features": ["Feature A", "Feature B"],
            "description": ["<p>Descrição longa do jogo.</p>"],
            "price": "29.99",
            "images": [],
            "categories": ["Video Games", "Games"],
        },
        {
            "parent_asin": "J_SEM_REVIEW",
            "title": "Jogo Sem Review",
            "features": [],
            "description": ["Só descrição aqui."],
            "price": "19.99",
            "images": [],
            "categories": ["Video Games", "Games"],
        },
        {
            "parent_asin": "J_SO_TITULO",
            "title": "Apenas Título",
            "features": None,
            "description": None,
            "price": None,
            "images": [],
            "categories": ["Video Games", "Games"],
        },
        {
            "parent_asin": "J_VAZIO",
            "title": "",
            "features": [],
            "description": [],
            "price": None,
            "images": [],
            "categories": ["Video Games", "Games"],
        },
    ]

    texto_longo = (
        "<p>REVIEW_CORTADA</p> "
        + " ".join(f"termo{i:03d}" for i in range(80))
        + " FINAL_FORA_DO_TETO"
    )
    reviews = [
        # Mais votada (> 500 chars -> será cortada)
        {
            "user_id": "u1",
            "parent_asin": "J_COMPLETO",
            "asin": "A1",
            "rating": 5.0,
            "timestamp": ts_treino - 5000,
            "helpful_vote": 12,
            "text": texto_longo,
        },
        # Segunda review (menor voto, não cortada)
        {
            "user_id": "u2",
            "parent_asin": "J_COMPLETO",
            "asin": "A1",
            "rating": 3.0,
            "timestamp": ts_treino - 1000,
            "helpful_vote": 2,
            "text": _review_texto("REVIEW_CURTA"),
        },
        # Review de validação não pode entrar
        {
            "user_id": "u_val",
            "parent_asin": "J_SEM_REVIEW",
            "asin": "A2",
            "rating": 5.0,
            "timestamp": ts_val,
            "helpful_vote": 99,
            "text": _review_texto("VAZAMENTO_VAL"),
        },
        # Review curta (< 100 chars) no treino não é elegível
        {
            "user_id": "u_curta",
            "parent_asin": "J_SEM_REVIEW",
            "asin": "A2",
            "rating": 4.0,
            "timestamp": ts_treino - 100,
            "helpful_vote": 5,
            "text": "Muito boa, recomendo!",
        },
    ]

    _escrever_jsonl(raw_dir / "meta_Video_Games.jsonl", meta)
    _escrever_jsonl(raw_dir / "Video_Games.jsonl", reviews)

    gerar_arquivos_base(dir_raw=raw_dir, dir_saida=art_dir, memory_limit="1GB")
    gerar_catalogo_com_reviews(dir_raw=raw_dir, dir_artefatos=art_dir, memory_limit="1GB")

    destino, resumo = gerar_segmentos(
        dir_raw=raw_dir,
        dir_artefatos=art_dir,
        memory_limit="1GB",
    )

    assert destino == (art_dir / "com_reviews_uteis" / "segmentos.parquet").resolve()
    assert destino.exists()
    assert resumo["conferencia"]["todos_identicos"] is True
    assert resumo["conferencia"]["total_jogos"] == 4
    assert resumo["contagens"]["reviews_cortadas"] == 1
    assert resumo["contagens"]["jogos_com_reviews"] == 1
    assert resumo["contagens"]["jogos_sem_reviews"] == 3

    df_seg = pd.read_parquet(destino)
    assert tuple(df_seg.columns) == COLUNAS_SEGMENTOS

    # Jogo completo: titulo, features, descricao, review 1 (cortada), review 2
    j_comp = df_seg[df_seg["parent_asin"] == "J_COMPLETO"].sort_values("ordem")
    assert list(j_comp["parte"]) == ["titulo", "features", "descricao", "review", "review"]
    assert list(j_comp["ordem"]) == [1, 2, 3, 4, 5]
    assert j_comp.iloc[0]["texto"] == "Fallout Demo"
    assert j_comp.iloc[1]["texto"] == "Feature A Feature B"
    assert j_comp.iloc[2]["texto"] == "Descrição longa do jogo."
    assert pd.isna(j_comp.iloc[0]["nota"])
    assert pd.isna(j_comp.iloc[1]["cortada"])

    rev1 = j_comp.iloc[3]
    assert rev1["nota"] == 5
    assert rev1["helpful_vote"] == 12
    assert rev1["timestamp"] == ts_treino - 5000
    assert bool(rev1["cortada"]) is True
    assert len(rev1["texto"]) <= 500
    assert "FINAL_FORA_DO_TETO" not in rev1["texto"]

    rev2 = j_comp.iloc[4]
    assert rev2["nota"] == 3
    assert rev2["helpful_vote"] == 2
    assert bool(rev2["cortada"]) is False

    # Jogo sem features e sem reviews: só titulo e descricao
    j_sem = df_seg[df_seg["parent_asin"] == "J_SEM_REVIEW"].sort_values("ordem")
    assert list(j_sem["parte"]) == ["titulo", "descricao"]

    # Jogo só com título: sem bloco vazio para features ou descrição
    j_tit = df_seg[df_seg["parent_asin"] == "J_SO_TITULO"]
    assert list(j_tit["parte"]) == ["titulo"]

    # Jogo completamente sem texto não gera bloco vazio e ainda passa na conferência
    assert df_seg[df_seg["parent_asin"] == "J_VAZIO"].empty


def test_conferir_segmentos_falha_quando_texto_diverge(tmp_path: Path) -> None:
    df_sem = pd.DataFrame([{"parent_asin": "J1", "texto": "Titulo Descricao"}])
    df_com = pd.DataFrame([{"parent_asin": "J1", "texto": "Titulo Descricao Review texto"}])
    df_seg_ruim = pd.DataFrame(
        [
            {
                "parent_asin": "J1",
                "ordem": 1,
                "parte": "titulo",
                "texto": "Titulo alterado",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
            {
                "parent_asin": "J1",
                "ordem": 2,
                "parte": "descricao",
                "texto": "Descricao",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
            {
                "parent_asin": "J1",
                "ordem": 3,
                "parte": "review",
                "texto": "Review texto",
                "nota": 5,
                "helpful_vote": 1,
                "timestamp": 1600000000000,
                "cortada": False,
            },
        ]
    )

    with pytest.raises(ValueError, match="Divergência na conferência"):
        conferir_segmentos(df_seg_ruim, df_sem, df_com)
