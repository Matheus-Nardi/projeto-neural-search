"""Testes unitários e de integração do pacote src.dados (T01).

Usa exclusivamente dados sintéticos pequenos em diretórios temporários
(nunca grava em config.ARTEFATOS nem modifica config.RAW).
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.contratos import validar_parquet
from src.dados.gerar import gerar_arquivos_base
from src.dados.texto import (
    consulta_cita_titulo,
    contem_entidade_html,
    contem_marca_html,
    limpar_html,
    limpar_titulo,
    normalizar_texto,
    remover_sufixo_plataforma,
)


def _escrever_jsonl(caminho: Path, registros: list[dict], *, compactado: bool = False) -> None:
    if compactado:
        with gzip.open(caminho, "wt", encoding="utf-8") as arq:
            for reg in registros:
                arq.write(json.dumps(reg, ensure_ascii=False) + "\n")
    else:
        with open(caminho, "w", encoding="utf-8") as arq:
            for reg in registros:
                arq.write(json.dumps(reg, ensure_ascii=False) + "\n")


def _texto_valido(prefixo: str) -> str:
    """Garante string com >= 100 caracteres para passar no filtro de consulta."""
    base = (
        f"{prefixo} Great gameplay loop, responsive controls, atmospheric soundtrack, "
        "and plenty of replay value across every single level."
    )
    assert len(base) >= config.TAMANHO_MIN_CONSULTA
    return base


# ---------------------------------------------------------------------------
# Testes de limpeza de HTML (src/dados/texto.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bruto", "esperado"),
    [
        ("Line one<br />Line two<br>Line three", "Line one Line two Line three"),
        ("<p>Intro</p><b>Bold</b> and <i>italic</i>", "Intro Bold and italic"),
        (
            'See <a href="https://example.com" target="_blank">details</a> now.',
            "See details now.",
        ),
        ("<ul><li>Item 1</li><li>Item 2</li></ul>", "Item 1 Item 2"),
        ("Hidden <!-- comment --> text", "Hidden text"),
        ("Tom &amp; Jerry &#34;Edition&#34; &apos;99 &copy;", 'Tom & Jerry "Edition" \'99 ©'),
        ("Hello.&Nbsp;  World\n\t&nbsp;again!", "Hello. World again!"),
        # Não apagar usos de "<" que não sejam marca HTML
        ("I love this game <3", "I love this game <3"),
        ("Score a < b and c > d", "Score a < b and c > d"),
        ("Wait &lt;3 and &lt;$40 for &lt;10 year olds", "Wait <3 and <$40 for <10 year olds"),
        ("Is <Infinite Stratos> 2 Ignition Hearts", "Is <Infinite Stratos> 2 Ignition Hearts"),
        ("Arrows <> and &lt;link> stay literal", "Arrows <> and <link> stay literal"),
        ("Impact &drop; protection", "Impact &drop; protection"),
        ("", ""),
    ],
)
def test_limpar_html(bruto: str, esperado: str) -> None:
    assert limpar_html(bruto) == esperado


def test_detectores_marca_e_entidade_html() -> None:
    assert contem_marca_html("Hello<br />world")
    assert contem_marca_html('<a href="x">ok</a>')
    assert not contem_marca_html("Love it <3")
    assert not contem_marca_html("a < b and c > d")
    assert not contem_marca_html("Is <Infinite Stratos> 2")

    assert contem_entidade_html("Tom &amp; Jerry")
    assert contem_entidade_html("Quote &#34;hi&#34;")
    assert contem_entidade_html("Space&Nbsp;here")
    assert contem_entidade_html("Love &lt;3")
    assert not contem_entidade_html("Impact &drop; protection")
    assert not contem_entidade_html("Plain text without entities")


# ---------------------------------------------------------------------------
# Testes de limpeza de título e cita_titulo (src/dados/texto.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bruto", "esperado"),
    [
        ("NBA 2K17 - PlayStation 4", "NBA 2K17"),
        ("FIFA 22 - PS4 [Digital Code]", "FIFA 22"),
        ("Halo Infinite - Xbox One (Renewed)", "Halo Infinite"),
        ("Elden Ring (PS5)", "Elden Ring"),
        ("Hollow Knight [Download]", "Hollow Knight"),
        ("Mario Kart 8 Deluxe - Nintendo Switch [Digital Code] (UK Import)", "Mario Kart 8 Deluxe"),
        (
            "The Legend of Zelda - Breath of the Wild - Nintendo Switch",
            "The Legend of Zelda - Breath of the Wild",
        ),
        ("Fallout: New Vegas - PC/Mac", "Fallout: New Vegas"),
        ("", ""),
    ],
)
def test_remover_sufixo_plataforma(bruto: str, esperado: str) -> None:
    assert remover_sufixo_plataforma(bruto) == esperado


def test_normalizar_e_limpar_titulo() -> None:
    assert normalizar_texto("Assassin's Creed: II!") == "assassins creed ii"
    assert normalizar_texto("Assassins   Creed II") == "assassins creed ii"
    assert limpar_titulo("Grand Theft Auto: San Andreas - PlayStation 2") == (
        "grand theft auto san andreas"
    )
    assert limpar_titulo("<b>Ratchet &amp; Clank</b> - PlayStation 4") == "ratchet clank"
    assert limpar_titulo("") == ""


def test_consulta_cita_titulo() -> None:
    assert consulta_cita_titulo(
        "I spent 80 hours in Grand Theft Auto: San Andreas and still find new secrets.",
        "Grand Theft Auto: San Andreas - PlayStation 2",
    )
    assert consulta_cita_titulo(
        "I loved playing assassins creed brotherhood on my weekend.",
        "Assassin's Creed: Brotherhood (Xbox 360)",
    )
    # Marca HTML entre palavras do título não impede detecção após limpeza
    assert consulta_cita_titulo(
        "Played Chrono<br />Quest all night &amp; loved it!",
        "Chrono Quest - PlayStation 4",
    )
    # Título curto não pode casar dentro de outra palavra ("gun" em "begun")
    assert not consulta_cita_titulo(
        "I had barely begun the campaign when I fell in love with the combat.",
        "Gun - PC",
    )
    assert consulta_cita_titulo(
        "Honestly, Gun is still one of my favorite western shooters ever made.",
        "Gun - PC",
    )
    # Menção parcial não conta como título completo
    assert not consulta_cita_titulo(
        "Loved Fallout and its huge wasteland exploration.",
        "Fallout 4 - PlayStation 4",
    )
    # Título vazio nunca deve dar positivo
    assert not consulta_cita_titulo("Any text here should never match an empty title.", "")


# ---------------------------------------------------------------------------
# Testes de integração da geração de arquivos base (src/dados/gerar.py)
# ---------------------------------------------------------------------------


def _criar_base_sintetica(dir_raw: Path, *, compactado: bool = False) -> None:
    """Cria uma mini base sintética cobrindo todas as regras de negócio da T01."""
    ts_treino_1 = config.TS_FIM_TREINO - 10_000
    ts_treino_2 = config.TS_FIM_TREINO - 5_000
    ts_val_1 = config.TS_FIM_TREINO  # limite inferior inclusivo da validação
    ts_val_2 = config.TS_FIM_VAL - 1  # limite superior exclusivo da validação
    ts_test_1 = config.TS_FIM_VAL  # limite inferior inclusivo do teste
    ts_test_2 = config.TS_FIM_TESTE - 1  # limite superior exclusivo do teste
    ts_pos_corte = config.TS_FIM_TESTE  # deve ser descartado do teste

    meta = [
        # Jogo 1: conhecido no treino, com HTML e entidades em title/features/description
        {
            "parent_asin": "GAME_A",
            "title": "Chrono &amp; Quest - PlayStation 4 [Digital Code]",
            "features": ["<b>Open world</b> RPG", "Co-op&Nbsp;mode"],
            "description": ["<p>Explore ancient ruins</p><br />and defeat bosses."],
            "price": "39.99",
            "images": [
                {"variant": "PT01", "large": "https://img.invalid/pt01.jpg"},
                {"variant": "MAIN", "large": "https://img.invalid/game_a_main.jpg"},
            ],
            "categories": ["Video Games", "PlayStation 4", "Games"],
        },
        # Jogo 2: empate em n_treino com GAME_A (testa desempate por parent_asin)
        # Sem features nem description -> texto = só título; preço não numérico; uso literal <...>
        {
            "parent_asin": "GAME_B",
            "title": "Speed <Drift> (PC)",
            "features": [],
            "description": [],
            "price": "from 19.99",
            "images": [{"variant": "PT01", "thumb": "https://img.invalid/game_b_thumb.jpg"}],
            "categories": ["Video Games", "PC", "Games"],
        },
        # Jogo 3: item novo (sem review no treino), sem imagem, sem preço
        {
            "parent_asin": "GAME_C",
            "title": "Silent Echoes - Nintendo Switch",
            "features": ["Atmospheric horror"],
            "description": [],
            "price": None,
            "images": [],
            "categories": ["Video Games", "Nintendo Switch", "Games"],
        },
        # Jogo 4: sem título (caso real encontrado em 3 itens da base), preço "—"
        {
            "parent_asin": "GAME_D",
            "title": "",
            "features": ["Puzzle mode"],
            "description": [],
            "price": "—",
            "images": [],
            "categories": ["Video Games", "PC", "Games"],
        },
        # Não jogo 1: acessório (deve ser excluído do catálogo)
        {
            "parent_asin": "ACC_1",
            "title": "Pro Controller",
            "features": ["Wireless"],
            "description": [],
            "price": "59.99",
            "images": [],
            "categories": ["Video Games", "PlayStation 4", "Accessories", "Controllers"],
        },
        # Não jogo 2: categoria incompleta (para na plataforma, sem 'Games')
        {
            "parent_asin": "INC_1",
            "title": "Incomplete Cat Game",
            "features": [],
            "description": [],
            "price": "19.99",
            "images": [],
            "categories": ["Video Games", "PC"],
        },
        # Não jogo 3: sem categoria
        {
            "parent_asin": "SEMCAT_1",
            "title": "No Category Item",
            "features": [],
            "description": [],
            "price": None,
            "images": [],
            "categories": [],
        },
    ]

    texto_vazado = _texto_valido("Duplicate text across train and test for U1 on GAME_A.")
    texto_empate_ts = _texto_valido("Same timestamp duplicate with different ratings for U2.")
    # Texto com >= 100 chars no original por causa de <br />, mas < 100 após limpeza de HTML.
    # Deve permanecer nas consultas porque o filtro de 100 chars é aplicado ANTES da limpeza.
    texto_encolhe_pos_html = "Great puzzle game!" + "<br />" * 14 + " Loved it &lt;3"
    assert len(texto_encolhe_pos_html) >= config.TAMANHO_MIN_CONSULTA
    assert len(limpar_html(texto_encolhe_pos_html)) < config.TAMANHO_MIN_CONSULTA

    reviews = [
        # --- TREINO ---
        {
            "user_id": "U1",
            "parent_asin": "GAME_A",
            "asin": "A1",
            "rating": 5.0,
            "timestamp": ts_treino_1,
            "text": texto_vazado,
        },
        # Duplicata exata no mesmo timestamp e notas diferentes (3 e 5): mantém nota 3
        {
            "user_id": "U2",
            "parent_asin": "GAME_A",
            "asin": "A2",
            "rating": 5.0,
            "timestamp": ts_treino_2,
            "text": texto_empate_ts,
        },
        {
            "user_id": "U2",
            "parent_asin": "GAME_A",
            "asin": "A1",
            "rating": 3.0,
            "timestamp": ts_treino_2,
            "text": texto_empate_ts,
        },
        # GAME_B recebe 2 reviews no treino (empata com GAME_A em n_treino = 2)
        {
            "user_id": "U3",
            "parent_asin": "GAME_B",
            "asin": "B1",
            "rating": 4.0,
            "timestamp": ts_treino_1,
            "text": "Short train review 1.",
        },
        {
            "user_id": "U4",
            "parent_asin": "GAME_B",
            "asin": "B2",
            "rating": 5.0,
            "timestamp": ts_treino_2,
            "text": "Short train review 2.",
        },
        # Review de acessório (deve ser ignorada)
        {
            "user_id": "U1",
            "parent_asin": "ACC_1",
            "asin": "ACC1",
            "rating": 5.0,
            "timestamp": ts_test_1,
            "text": _texto_valido("Accessory review should not enter queries."),
        },
        # --- VALIDAÇÃO ---
        # Consulta válida na validação: cita título com HTML/entidade no meio ("Chrono<br />&amp; Quest")
        {
            "user_id": "U5",
            "parent_asin": "GAME_A",
            "asin": "A1",
            "rating": 5.0,
            "timestamp": ts_val_1,
            "text": _texto_valido("Chrono<br />&amp; Quest amazed me from start to finish &lt;3"),
        },
        # Consulta válida na validação: item novo (GAME_C), sem citar título, com "a < b"
        {
            "user_id": "U6",
            "parent_asin": "GAME_C",
            "asin": "C1",
            "rating": 4.0,
            "timestamp": ts_val_2,
            "text": _texto_valido("Spooky horror where price a < b and smart puzzles shine."),
        },
        # Curta (< 100 chars): 99 caracteres -> excluída das consultas
        {
            "user_id": "U7",
            "parent_asin": "GAME_A",
            "asin": "A1",
            "rating": 5.0,
            "timestamp": ts_val_1 + 10,
            "text": "x" * 99,
        },
        # Nota 3 -> excluída das consultas
        {
            "user_id": "U8",
            "parent_asin": "GAME_A",
            "asin": "A1",
            "rating": 3.0,
            "timestamp": ts_val_1 + 20,
            "text": _texto_valido("Average experience, not worth four stars."),
        },
        # --- TESTE (até corte) ---
        # Duplicata do treino (mesmo U1, GAME_A, texto_vazado): DEVE ser removida pela dedup!
        {
            "user_id": "U1",
            "parent_asin": "GAME_A",
            "asin": "A2",
            "rating": 5.0,
            "timestamp": ts_test_1,
            "text": texto_vazado,
        },
        # Mesmo par (U1, GAME_A), mas TEXTO DIFERENTE: DEVE ficar!
        {
            "user_id": "U1",
            "parent_asin": "GAME_A",
            "asin": "A2",
            "rating": 5.0,
            "timestamp": ts_test_1 + 100,
            "text": _texto_valido("Different text from the same user on the same game."),
        },
        # Duplicata dentro do próprio teste (U9, GAME_C, mesmo texto com <br />): fica só a mais antiga
        {
            "user_id": "U9",
            "parent_asin": "GAME_C",
            "asin": "C1",
            "rating": 5.0,
            "timestamp": ts_test_1 + 200,
            "text": _texto_valido("Silent<br />Echoes is terrifying and brilliantly paced."),
        },
        {
            "user_id": "U9",
            "parent_asin": "GAME_C",
            "asin": "C2",
            "rating": 4.0,
            "timestamp": ts_test_1 + 300,
            "text": _texto_valido("Silent<br />Echoes is terrifying and brilliantly paced."),
        },
        # >= 100 chars antes da limpeza de HTML, < 100 após limpeza -> DEVE ficar!
        {
            "user_id": "U10",
            "parent_asin": "GAME_D",
            "asin": "D1",
            "rating": 4.0,
            "timestamp": ts_test_2,
            "text": texto_encolhe_pos_html,
        },
        # --- PÓS-CORTE (>= TS_FIM_TESTE): não pode entrar em consultas_test ---
        {
            "user_id": "U11",
            "parent_asin": "GAME_B",
            "asin": "B1",
            "rating": 5.0,
            "timestamp": ts_pos_corte,
            "text": _texto_valido("Speed Drift after April 2023 cutoff."),
        },
    ]

    sufixo = ".jsonl.gz" if compactado else ".jsonl"
    _escrever_jsonl(dir_raw / f"meta_Video_Games{sufixo}", meta, compactado=compactado)
    _escrever_jsonl(dir_raw / f"Video_Games{sufixo}", reviews, compactado=compactado)


def test_gerar_arquivos_base_regras_completas(tmp_path: Path) -> None:
    dir_raw = tmp_path / "raw"
    dir_saida = tmp_path / "saida"
    dir_raw.mkdir()
    _criar_base_sintetica(dir_raw)

    caminhos, relatorio = gerar_arquivos_base(dir_raw=dir_raw, dir_saida=dir_saida)

    # Todos os arquivos validam nos contratos
    catalogo = validar_parquet(caminhos["catalogo"], "catalogo")
    popularidade = validar_parquet(caminhos["popularidade"], "popularidade")
    val = validar_parquet(caminhos["consultas_val"], "consultas")
    test = validar_parquet(caminhos["consultas_test"], "consultas")

    # Catálogo: exatamente os 4 jogos (excluiu ACC_1, INC_1 e SEMCAT_1)
    assert list(catalogo["parent_asin"]) == ["GAME_A", "GAME_B", "GAME_C", "GAME_D"]
    cat_idx = catalogo.set_index("parent_asin")

    # Título e texto limpos de HTML/entidades, preservando <Drift>
    assert cat_idx.loc["GAME_A", "titulo"] == "Chrono & Quest - PlayStation 4 [Digital Code]"
    assert cat_idx.loc["GAME_A", "texto"] == (
        "Chrono & Quest - PlayStation 4 [Digital Code] "
        "Open world RPG Co-op mode Explore ancient ruins and defeat bosses."
    )
    assert cat_idx.loc["GAME_B", "titulo"] == "Speed <Drift> (PC)"
    assert cat_idx.loc["GAME_B", "texto"] == "Speed <Drift> (PC)"
    assert cat_idx.loc["GAME_D", "titulo"] == ""
    assert cat_idx.loc["GAME_D", "texto"] == "Puzzle mode"

    # Imagem: prioriza MAIN/large, fallback thumb, None quando vazia
    assert cat_idx.loc["GAME_A", "imagem"] == "https://img.invalid/game_a_main.jpg"
    assert cat_idx.loc["GAME_B", "imagem"] == "https://img.invalid/game_b_thumb.jpg"
    assert pd.isna(cat_idx.loc["GAME_C", "imagem"])

    # Preço: numérico ok, "from 19.99" e "—" viram None e entram no contador
    assert cat_idx.loc["GAME_A", "preco"] == pytest.approx(39.99)
    assert pd.isna(cat_idx.loc["GAME_B", "preco"])
    assert pd.isna(cat_idx.loc["GAME_C", "preco"])
    assert pd.isna(cat_idx.loc["GAME_D", "preco"])
    assert relatorio.jogos_preco_nao_numerico == 2

    # Estatísticas de treino: só treino deduplicado
    assert cat_idx.loc["GAME_A", "n_reviews_treino"] == 2
    assert cat_idx.loc["GAME_A", "nota_media_treino"] == pytest.approx(4.0)
    assert cat_idx.loc["GAME_B", "n_reviews_treino"] == 2
    assert cat_idx.loc["GAME_B", "nota_media_treino"] == pytest.approx(4.5)
    assert cat_idx.loc["GAME_C", "n_reviews_treino"] == 0
    assert pd.isna(cat_idx.loc["GAME_C", "nota_media_treino"])
    assert cat_idx.loc["GAME_D", "n_reviews_treino"] == 0
    assert pd.isna(cat_idx.loc["GAME_D", "nota_media_treino"])

    # Popularidade: só n_treino > 0, desempate por parent_asin ASC
    assert list(popularidade["parent_asin"]) == ["GAME_A", "GAME_B"]
    assert list(popularidade["n_treino"]) == [2, 2]
    assert list(popularidade["posicao"]) == [1, 2]

    # Validação: 2 consultas válidas com texto limpo e <3 / "a < b" preservados
    assert len(val) == 2
    assert list(val["parent_asin"]) == ["GAME_A", "GAME_C"]
    assert list(val["item_novo"]) == [False, True]
    assert list(val["cita_titulo"]) == [True, False]
    assert list(val["query_id"]) == ["val_00000", "val_00001"]
    assert "<br" not in val.iloc[0]["texto"]
    assert "Chrono & Quest" in val.iloc[0]["texto"]
    assert "<3" in val.iloc[0]["texto"]
    assert "a < b" in val.iloc[1]["texto"]

    # Teste:
    # - texto_vazado de U1 removido (ficou no treino)
    # - texto diferente de U1 em GAME_A mantido
    # - duplicata de U9 em GAME_C reduzida a 1, <br /> limpo -> "Silent Echoes" detectado
    # - U10 em GAME_D mantido mesmo ficando < 100 chars após limpar <br />
    # - U11 pós-corte descartado
    assert len(test) == 3
    assert list(test["parent_asin"]) == ["GAME_A", "GAME_C", "GAME_D"]
    assert list(test["nota"]) == [5, 5, 4]
    assert list(test["item_novo"]) == [False, True, True]
    assert list(test["cita_titulo"]) == [False, True, False]
    assert list(test["query_id"]) == ["test_00000", "test_00001", "test_00002"]
    assert "<br" not in test.iloc[1]["texto"]
    assert test.iloc[2]["texto"] == "Great puzzle game! Loved it <3"
    assert len(test.iloc[2]["texto"]) < config.TAMANHO_MIN_CONSULTA

    # Conferência de contagens do relatório
    assert relatorio.itens_meta_total == 7
    assert relatorio.itens_catalogo_jogos == 4
    assert relatorio.reviews_brutas_total == 16
    assert relatorio.reviews_jogos_antes_dedup == 15
    assert relatorio.reviews_jogos_depois_dedup == 12
    assert relatorio.reviews_jogos_removidas_dedup == 3
    assert relatorio.reviews_jogos_descartadas_pos_corte == 1
    assert relatorio.consultas_val_menor_100_pos_html == 0
    assert relatorio.consultas_test_antes_dedup_ate_corte == 5
    assert relatorio.consultas_test == 3
    assert relatorio.consultas_test_menor_100_pos_html == 1
    assert relatorio.duplicatas_chave_apos_dedup == 0
    assert "Relatório de geração" in relatorio.resumo_texto()


def test_determinismo_entre_execucoes(tmp_path: Path) -> None:
    dir_raw = tmp_path / "raw"
    dir_raw.mkdir()
    _criar_base_sintetica(dir_raw)

    saida_1 = tmp_path / "exec_1"
    saida_2 = tmp_path / "exec_2"

    caminhos_1, _ = gerar_arquivos_base(dir_raw=dir_raw, dir_saida=saida_1)
    caminhos_2, _ = gerar_arquivos_base(dir_raw=dir_raw, dir_saida=saida_2)

    for chave in ("catalogo", "popularidade", "consultas_val", "consultas_test"):
        df1 = pd.read_parquet(caminhos_1[chave])
        df2 = pd.read_parquet(caminhos_2[chave])
        pd.testing.assert_frame_equal(df1, df2)


def test_suporte_jsonl_gz_e_cli(tmp_path: Path) -> None:
    dir_raw = tmp_path / "raw_gz"
    dir_saida = tmp_path / "saida_cli"
    dir_raw.mkdir()
    _criar_base_sintetica(dir_raw, compactado=True)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.dados.gerar",
            "--raw",
            str(dir_raw),
            "--saida",
            str(dir_saida),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Arquivos validados e gravados:" in proc.stdout
    for nome, esquema in (
        ("catalogo.parquet", "catalogo"),
        ("popularidade.parquet", "popularidade"),
        ("consultas_val.parquet", "consultas"),
        ("consultas_test.parquet", "consultas"),
    ):
        validar_parquet(dir_saida / nome, esquema)
