"""Testes unitários e de integração do modo 'sem cola' (T09).

Usa exclusivamente dados sintéticos pequenos em diretórios temporários
(nunca lê nem grava em ``config.ARTEFATOS``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.avaliacao.avaliar import avaliar_split
from src.avaliacao.sem_cola import (
    conferir_resultados_antes,
    executar_sem_cola,
    gerar_consultas_sem_cola,
    medir_mencoes_parciais,
    remover_titulo,
)
from src.busca.gerar_resultados import gerar_resultados
from src.contratos import validar_parquet
from src.dados.texto import consulta_cita_titulo


# ---------------------------------------------------------------------------
# Testes unitários de remoção do título (remover_titulo)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("texto", "titulo", "esperado"),
    [
        # Caixa mista e maiúsculas
        (
            "I spent 100 hours in ELDEN RING and loved every boss fight.",
            "Elden Ring (PS5)",
            "I spent 100 hours in and loved every boss fight.",
        ),
        (
            "elden ring is easily my favorite RPG of the decade.",
            "Elden Ring - PlayStation 5 [Digital Code]",
            "is easily my favorite RPG of the decade.",
        ),
        # Pontuação no título e no texto preservando o resto
        (
            "I spent 80 hours in Grand Theft Auto: San Andreas, and still find secrets!",
            "Grand Theft Auto: San Andreas - PlayStation 2",
            "I spent 80 hours in, and still find secrets!",
        ),
        (
            "Played Grand Theft Auto - San Andreas yesterday.",
            "Grand Theft Auto: San Andreas - PlayStation 2",
            "Played yesterday.",
        ),
        # Apóstrofo no título e no texto (ASCII e tipográfico)
        (
            "I really enjoyed Assassin's Creed: Brotherhood on weekends.",
            "Assassin's Creed: Brotherhood (Xbox 360)",
            "I really enjoyed on weekends.",
        ),
        (
            "Honestly assassins creed brotherhood still holds up!",
            "Assassin's Creed: Brotherhood - Xbox 360",
            "Honestly still holds up!",
        ),
        (
            "Demon\u2019s Souls has tough combat and great atmosphere.",
            "Demon's Souls - PlayStation 5",
            "has tough combat and great atmosphere.",
        ),
        # Repetição do título na mesma consulta
        (
            "Elden Ring is great. Honestly, ELDEN RING changed open-world games forever!",
            "Elden Ring (PS5)",
            "is great. Honestly, changed open-world games forever!",
        ),
        # Título no fim da frase (remove espaço sobrando antes do ponto)
        (
            "Nothing compares to Hollow Knight.",
            "Hollow Knight [Download]",
            "Nothing compares to.",
        ),
        # Fronteira de palavra: "Gun" não pode apagar "begun"
        (
            "I had barely begun playing Gun yesterday and already liked it.",
            "Gun - PC",
            "I had barely begun playing yesterday and already liked it.",
        ),
        # Apenas o título -> string vazia
        (
            "Stardew Valley",
            "Stardew Valley - Nintendo Switch [Digital Code]",
            "",
        ),
        # Re-formação após corte interno ("A A B B" com título "A B")
        (
            "A A B B",
            "A B - PC",
            "",
        ),
        # Marca HTML dentro do título na consulta
        (
            "Played Chrono<br />Quest all night &amp; loved it!",
            "Chrono Quest - PlayStation 4",
            "Played all night & loved it!",
        ),
    ],
)
def test_remover_titulo_casos_positivos(texto: str, titulo: str, esperado: str) -> None:
    assert consulta_cita_titulo(texto, titulo)
    resultado = remover_titulo(texto, titulo)
    assert resultado == esperado
    assert not consulta_cita_titulo(resultado, titulo)


@pytest.mark.parametrize(
    ("texto", "titulo"),
    [
        # Título ausente (preserva até espaços múltiplos e pontuação originais)
        (
            "Great combat,   responsive controls, and awesome soundtrack !",
            "Elden Ring (PS5)",
        ),
        # Substring dentro de outra palavra ("gun" em "begun")
        (
            "I had barely begun the campaign when I fell in love with the combat.",
            "Gun - PC",
        ),
        # Menção parcial não deve mudar (critério idêntico ao cita_titulo da T01)
        (
            "Loved Fallout and its huge wasteland exploration.",
            "Fallout 4 - PlayStation 4",
        ),
        # Título vazio ou só sufixo de plataforma
        ("Any review text should remain untouched.", ""),
        ("Any review text should remain untouched.", "(PS4)"),
        # Consulta vazia
        ("", "Elden Ring"),
    ],
)
def test_remover_titulo_nao_altera_quando_ausente(texto: str, titulo: str) -> None:
    assert not consulta_cita_titulo(texto, titulo)
    assert remover_titulo(texto, titulo) == texto


# ---------------------------------------------------------------------------
# Testes de diagnóstico e menções parciais
# ---------------------------------------------------------------------------


def test_medir_mencoes_parciais_detecta_palavra_bigrama_e_sigla() -> None:
    titulos = {
        "G1": "Metroid Prime - GameCube",
        "G2": "The Great Ace Attorney Chronicles - Nintendo Switch",
        "G3": "Grand Theft Auto: San Andreas - PlayStation 2",
        "G4": "Stardew Valley - Nintendo Switch",
    }
    antes = pd.DataFrame(
        {
            "query_id": ["q1", "q2", "q3", "q4"],
            "parent_asin": ["G1", "G2", "G3", "G4"],
            "texto": [
                "Metroid Prime is my favorite in the Metroid series.",
                "The Great Ace Attorney Chronicles brings Ace Attorney to modern consoles.",
                "Grand Theft Auto: San Andreas is peak GTASA nostalgia.",
                "Stardew Valley has cozy farming and relaxing music.",
            ],
        }
    )
    depois = antes.copy()
    depois["texto"] = [
        remover_titulo(t, titulos[a]) for t, a in zip(antes["texto"], antes["parent_asin"])
    ]

    mp = medir_mencoes_parciais(antes, depois, titulos)
    assert mp["n_afetadas"] == 4
    # q1 tem "metroid", q2 tem "ace"/"attorney" (+ bigrama "ace attorney"), q3 tem sigla "gtasa"
    assert mp["com_palavra_significativa"] == 2
    assert mp["com_bigrama_titulo"] == 1
    assert mp["com_sigla_titulo"] == 1
    assert mp["com_alguma_mencao_parcial"] == 3


def test_gerar_consultas_sem_cola_preserva_esquema_e_nao_afetadas() -> None:
    catalogo = pd.DataFrame(
        {
            "parent_asin": ["G1", "G2"],
            "titulo": ["Elden Ring (PS5)", "Hollow Knight [Download]"],
            "texto": ["Elden Ring open world dark fantasy", "Hollow Knight bug metroidvania"],
            "imagem": [None, None],
            "preco": [59.99, 14.99],
            "nota_media_treino": [4.8, 4.9],
            "n_reviews_treino": [50, 30],
        }
    )
    texto_q1 = "I loved Elden Ring, amazing bosses and exploration across the whole map!"
    texto_q2 = "Wonderful metroidvania   with tight platforming and atmospheric caves."
    consultas = pd.DataFrame(
        {
            "query_id": ["val_00000", "val_00001"],
            "texto": [texto_q1, texto_q2],
            "parent_asin": ["G1", "G2"],
            "nota": [5, 5],
            "timestamp": [config.TS_FIM_TREINO + 1, config.TS_FIM_TREINO + 2],
            "item_novo": [False, False],
            "cita_titulo": [True, False],
        }
    )

    sem_cola, stats = gerar_consultas_sem_cola(consultas, catalogo)
    assert list(sem_cola["query_id"]) == ["val_00000", "val_00001"]
    assert list(sem_cola["cita_titulo"]) == [True, False]
    assert sem_cola.loc[0, "texto"] == (
        "I loved, amazing bosses and exploration across the whole map!"
    )
    assert sem_cola.loc[1, "texto"] == texto_q2  # intacta, inclusive espaços múltiplos
    assert stats["n_total_val"] == 2
    assert stats["n_cita_titulo"] == 1
    assert stats["n_texto_alterado"] == 1
    assert stats["n_alteradas_fora_grupo"] == 0
    assert stats["n_ainda_cita_titulo_pos_remocao"] == 0


# ---------------------------------------------------------------------------
# Teste de integração completo em diretório temporário (somente validação)
# ---------------------------------------------------------------------------


def _montar_cenario_sintetico(pasta: Path) -> None:
    """Cria catálogo, popularidade, consultas_val (SEM consultas_test!) e resultados."""
    catalogo = pd.DataFrame(
        {
            "parent_asin": ["J1", "J2", "J3", "J4", "J5", "J6"],
            "titulo": [
                "Zephyr Chronicles - PlayStation 5",
                "Quantum Drift (PC)",
                "Nebula Tactics [Digital Code]",
                "Crimson Blade - Xbox One",
                "Solaris Odyssey",
                "Frostborn Kingdom",
            ],
            "texto": [
                "Zephyr Chronicles action adventure crafting stealth",
                "Quantum Drift racing cars circuits turbo",
                "Nebula Tactics space fleet turn strategy",
                "Crimson Blade samurai katana duel combat",
                "Solaris Odyssey planet colony survival mining",
                "Frostborn Kingdom winter village builder snow",
            ],
            "imagem": [None] * 6,
            "preco": [49.99, 29.99, 39.99, 59.99, 19.99, 24.99],
            "nota_media_treino": [4.5, 4.2, 4.7, 4.4, 4.1, None],
            "n_reviews_treino": [100, 80, 60, 40, 20, 0],
        }
    )
    popularidade = pd.DataFrame(
        {
            "parent_asin": ["J1", "J2", "J3", "J4", "J5"],
            "n_treino": [100, 80, 60, 40, 20],
            "posicao": [1, 2, 3, 4, 5],
        }
    )
    # q1, q2, q3 citam o título e têm poucas pistas extras -> queda ao remover título
    # q4, q5 não citam o título -> devem ficar intactas
    consultas_val = pd.DataFrame(
        {
            "query_id": ["val_00000", "val_00001", "val_00002", "val_00003", "val_00004"],
            "texto": [
                "Zephyr Chronicles is super enjoyable and entertaining for everyone at home.",
                "Quantum Drift delivered hours of pure entertainment over the whole weekend.",
                "Nebula Tactics kept me hooked every evening with impressive polish overall.",
                "Awesome samurai katana duel combat with sharp parries and intense boss fights.",
                "Relaxing winter village builder in deep snow with cozy resource management.",
            ],
            "parent_asin": ["J1", "J2", "J3", "J4", "J6"],
            "nota": [5, 5, 4, 5, 4],
            "timestamp": [config.TS_FIM_TREINO + i * 1000 for i in range(5)],
            "item_novo": [False, False, False, False, True],
            "cita_titulo": [True, True, True, False, False],
        }
    )

    pasta.mkdir(parents=True, exist_ok=True)
    catalogo.to_parquet(pasta / "catalogo.parquet", index=False)
    popularidade.to_parquet(pasta / "popularidade.parquet", index=False)
    consultas_val.to_parquet(pasta / "consultas_val.parquet", index=False)

    # Propositalmente NÃO cria consultas_test.parquet: garante que sem_cola não lê o teste
    for metodo in ("popularidade", "tfidf", "bm25"):
        gerar_resultados(metodo, "val", dir_artefatos=pasta, k=6)
    avaliar_split("val", dir_artefatos=pasta, ks=(5, 10, 20, 100), n_bootstrap=50, seed=42)


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def test_executar_sem_cola_fluxo_completo_e_nao_sobrescreve_originais(
    tmp_path: Path,
) -> None:
    _montar_cenario_sintetico(tmp_path)

    arquivos_originais = [
        tmp_path / "catalogo.parquet",
        tmp_path / "popularidade.parquet",
        tmp_path / "consultas_val.parquet",
        tmp_path / "metricas.parquet",
        tmp_path / "resultados" / "popularidade_val.parquet",
        tmp_path / "resultados" / "tfidf_val.parquet",
        tmp_path / "resultados" / "bm25_val.parquet",
    ]
    hashes_antes = {arq: _sha256(arq) for arq in arquivos_originais}

    resumo = executar_sem_cola(
        dir_artefatos=tmp_path,
        tamanho_lote=2,
        n_bootstrap=50,
        seed=42,
        salvar=True,
    )

    # Nenhum arquivo existente em artefatos/ pode ser sobrescrito
    for arq, h_antes in hashes_antes.items():
        assert _sha256(arq) == h_antes, f"Arquivo original alterado: {arq}"

    # Conferência obrigatória do "antes" deve bater 100% para todos os métodos
    for metodo in ("popularidade", "tfidf", "bm25"):
        conf = resumo["conferencia_antes"][metodo]
        assert conf["ranking_identico"] is True
        assert conf["scores_compativeis"] is True
        assert conf["metricas_batem_oficial"] is True

    # Popularidade (controle) NÃO pode mudar
    comp = pd.DataFrame(resumo["comparacao_metodos"])
    pop_linhas = comp[comp["metodo"] == "popularidade"]
    assert not pop_linhas.empty
    assert (pop_linhas["diferenca"] == 0.0).all()
    assert (pop_linhas["dif_ic_inf"] == 0.0).all()
    assert (pop_linhas["dif_ic_sup"] == 0.0).all()

    # TF-IDF e BM25 devem cair no grupo afetado (consultas só tinham o título como pista)
    for metodo in ("tfidf", "bm25"):
        linha_r100 = comp[
            (comp["grupo"] == "afetadas")
            & (comp["metodo"] == metodo)
            & (comp["metrica"] == "recall")
            & (comp["k"] == 100)
        ].iloc[0]
        assert linha_r100["antes"] == pytest.approx(1.0)
        assert linha_r100["depois"] == pytest.approx(0.0)
        assert linha_r100["diferenca"] == pytest.approx(-1.0)

    # Comparação BM25 x TF-IDF produzida para antes, depois e diferença das quedas
    bt = pd.DataFrame(resumo["comparacao_bm25_tfidf"])
    assert set(bt["condicao"]) == {"antes", "depois", "diferenca_quedas"}

    # Artefatos exportados em sem_cola/ validam nos contratos
    dir_saida = tmp_path / "sem_cola"
    df_export = validar_parquet(dir_saida / "consultas_val_sem_cola.parquet", "consultas")
    df_orig = validar_parquet(tmp_path / "consultas_val.parquet", "consultas")
    assert list(df_export["query_id"]) == list(df_orig["query_id"])
    assert list(df_export["cita_titulo"]) == list(df_orig["cita_titulo"])

    for metodo in ("popularidade", "tfidf", "bm25"):
        validar_parquet(
            dir_saida / "resultados" / f"{metodo}_val_sem_cola.parquet",
            "resultados",
        )
    assert (dir_saida / "comparacao_metodos.parquet").exists()
    assert (dir_saida / "comparacao_bm25_tfidf.parquet").exists()
    assert (dir_saida / "resumo.json").exists()


def test_conferir_resultados_antes_relata_divergencia() -> None:
    oficial = pd.DataFrame(
        {
            "query_id": ["q1", "q1"],
            "parent_asin": ["J1", "J2"],
            "posicao": [1, 2],
            "score": [0.9, 0.5],
        }
    )
    divergente = pd.DataFrame(
        {
            "query_id": ["q1", "q1"],
            "parent_asin": ["J2", "J1"],
            "posicao": [1, 2],
            "score": [0.8, 0.4],
        }
    )
    conf = conferir_resultados_antes("tfidf", oficial, divergente, n_consultas_afetadas=1)
    assert conf.ranking_identico is False
    assert conf.scores_compativeis is False
    assert "diverge" in conf.detalhes.lower()


def test_cli_sem_cola_executa_com_json(tmp_path: Path) -> None:
    _montar_cenario_sintetico(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.avaliacao.sem_cola",
            "--artefatos",
            str(tmp_path),
            "--n-bootstrap",
            "30",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["split"] == "val"
    assert payload["remocao"]["n_cita_titulo"] == 3
    assert payload["remocao"]["n_texto_alterado"] == 3
