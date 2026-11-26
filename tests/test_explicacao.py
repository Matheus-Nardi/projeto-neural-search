"""Testes da explicação por termo dos motores léxicos TF-IDF e BM25 (T14).

A propriedade central: a soma das contribuições por termo é igual ao score que
``buscar`` devolve para o mesmo jogo (tolerância de ponto flutuante).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.busca.bm25 import BuscadorBM25
from src.busca.tfidf import BuscadorTFIDF

DOCS = [
    ("B0WOW001", "World of Warcraft Legion. Online RPG game with a long campaign."),
    ("B0WOW002", "World of Warcraft Classic. Online RPG with raids and a campaign."),
    ("B0FARM001", "Farm Simulator. Farming game: farm animals and grow crops on your farm."),
    ("B0FARM002", "Harvest Farm. Relaxing farming adventure on a farm."),
    ("B0RACE001", "Turbo Racing. Car racing circuit."),
    ("B0RACE002", "Turbo Drift. Car drift racing."),
]

CONSULTAS = [
    "farm",
    "farm farm farming",
    "world of warcraft",
    "world of warcraft farm zzzdesconhecido",
    "the farm racing",
    "Turbo CAR racing circuit",
]

TOL = 1e-5


@pytest.fixture(scope="module")
def mini(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    pasta = tmp_path_factory.mktemp("mini_explicacao")
    catalogo = pd.DataFrame(
        [
            {
                "parent_asin": asin,
                "titulo": texto.split(".")[0],
                "texto": texto,
                "imagem": None,
                "preco": None,
                "nota_media_treino": None,
                "n_reviews_treino": 0,
            }
            for asin, texto in DOCS
        ]
    )
    catalogo.to_parquet(pasta / "catalogo.parquet", index=False)
    return pasta, dict(DOCS)


@pytest.fixture(scope="module")
def tfidf(mini) -> BuscadorTFIDF:
    return BuscadorTFIDF(mini[0])


@pytest.fixture(scope="module")
def bm25(mini) -> BuscadorBM25:
    return BuscadorBM25(mini[0])


def _scores_por_asin(motor, consulta: str) -> dict[str, float]:
    return {r.parent_asin: r.score for r in motor.buscar(consulta, 100)}


@pytest.mark.parametrize("consulta", CONSULTAS)
def test_soma_das_contribuicoes_bate_com_score_do_buscar(mini, tfidf, bm25, consulta) -> None:
    _, textos = mini
    for motor in (tfidf, bm25):
        esperado = _scores_por_asin(motor, consulta)
        for asin, texto in textos.items():
            exp = motor.explicar(consulta, asin, texto)
            soma = sum(t["contribuicao"] for t in exp["termos"])
            assert soma == pytest.approx(exp["score"], abs=1e-12)
            assert soma == pytest.approx(esperado.get(asin, 0.0), abs=TOL), (
                motor.nome,
                consulta,
                asin,
            )
            assert exp["metodo"] == motor.nome
            if exp["termos"]:
                assert sum(t["percentual"] for t in exp["termos"]) == pytest.approx(100.0)
                contribs = [t["contribuicao"] for t in exp["termos"]]
                assert contribs == sorted(contribs, reverse=True)


def test_tfidf_contribuicao_e_peso_consulta_vezes_peso_documento(tfidf) -> None:
    exp = tfidf.explicar("farm farming", "B0FARM001")
    for t in exp["termos"]:
        assert t["contribuicao"] == pytest.approx(t["peso_consulta"] * t["peso_documento"])
    termos = {t["termo"] for t in exp["termos"]}
    assert {"farm", "farming"} <= termos


def test_tfidf_inclui_bigramas_e_le_parametros_do_motor(tfidf) -> None:
    exp = tfidf.explicar("world of warcraft", "B0WOW001")
    termos = {t["termo"]: t for t in exp["termos"]}
    # stopword "of" sai antes de formar o bigrama
    assert "world warcraft" in termos and termos["world warcraft"]["tipo"] == "bigrama"
    assert exp["parametros"]["ngram_range"] == list(tfidf.ngram_range)
    assert exp["parametros"]["min_df"] == tfidf.min_df
    assert any(s["termo"] == "of" and "stopword" in s["motivo"] for s in exp["sem_contribuicao"])


def test_bm25_le_parametros_e_termo_repetido_conta_varias_vezes(bm25) -> None:
    exp1 = bm25.explicar("farm", "B0FARM001")
    exp2 = bm25.explicar("farm farm", "B0FARM001")
    assert exp1["parametros"]["k1"] == bm25.k1
    assert exp1["parametros"]["b"] == bm25.b
    assert exp1["parametros"]["method"] == bm25.method
    assert exp2["score"] == pytest.approx(2 * exp1["score"])
    assert exp2["termos"][0]["ocorrencias_consulta"] == 2


def test_motivos_dos_termos_sem_contribuicao(tfidf, bm25) -> None:
    consulta = "farm of zzzdesconhecido racing"
    for motor in (tfidf, bm25):
        exp = motor.explicar(consulta, "B0FARM001")
        motivos = {s["termo"]: s["motivo"] for s in exp["sem_contribuicao"]}
        assert "stopword" in motivos["of"]
        assert "vocabulário" in motivos["zzzdesconhecido"]
        assert "ausente" in motivos["racing"]
        assert "farm" not in motivos


def test_asin_inexistente_levanta_keyerror(tfidf, bm25) -> None:
    for motor in (tfidf, bm25):
        with pytest.raises(KeyError):
            motor.explicar("farm", "NAO_EXISTE")


def test_consulta_vazia_ou_so_stopwords_devolve_explicacao_vazia(tfidf, bm25) -> None:
    for motor in (tfidf, bm25):
        for consulta in ("", "   ", "the of and"):
            exp = motor.explicar(consulta, "B0FARM001", "Farm")
            assert exp["score"] == 0.0 and exp["termos"] == [] and exp["trechos"] == []


# ---------------------------------------------------------------------------
# Trechos (posições para o destaque)
# ---------------------------------------------------------------------------


def _textos_dos_trechos(exp: dict, texto: str) -> list[str]:
    return [texto[t["inicio"] : t["fim"]] for t in exp["trechos"]]


@pytest.mark.parametrize("motor_nome", ["tfidf", "bm25"])
def test_destaque_palavra_inteira_farm_nao_destaca_farming(mini, tfidf, bm25, motor_nome) -> None:
    _, textos = mini
    motor = {"tfidf": tfidf, "bm25": bm25}[motor_nome]
    texto = textos["B0FARM001"]
    exp = motor.explicar("farm", "B0FARM001", texto)
    destacados = _textos_dos_trechos(exp, texto)
    assert destacados  # há ocorrências
    assert all(d.lower() == "farm" for d in destacados)
    assert len(destacados) == 3  # "Farm", "farm", "farm" (e não "Farming")


@pytest.mark.parametrize("motor_nome", ["tfidf", "bm25"])
def test_destaque_ignora_maiusculas_e_preserva_texto_original(mini, tfidf, bm25, motor_nome) -> None:
    _, textos = mini
    motor = {"tfidf": tfidf, "bm25": bm25}[motor_nome]
    texto = textos["B0FARM001"]
    exp = motor.explicar("FARM", "B0FARM001", texto)
    assert _textos_dos_trechos(exp, texto)[0] == "Farm"


def test_tfidf_bigrama_cobre_trecho_original_com_stopword(tfidf) -> None:
    texto = "World of Warcraft Legion. Online RPG game with a long campaign."
    exp = tfidf.explicar("world of warcraft", "B0WOW001", texto)
    por_termo: dict[str, list[str]] = {}
    for t in exp["trechos"]:
        por_termo.setdefault(t["termo"], []).append(texto[t["inicio"] : t["fim"]])
    assert por_termo["world warcraft"] == ["World of Warcraft"]
    assert por_termo["world"] == ["World"]
    assert por_termo["warcraft"] == ["Warcraft"]
    for t in exp["trechos"]:
        assert 0 <= t["inicio"] < t["fim"] <= len(texto)


def test_tfidf_tokenizacao_dos_trechos_coincide_com_o_analisador_do_sklearn(tfidf, mini) -> None:
    """Todo termo do analisador do motor que contribui para o score aparece nos trechos."""
    _, textos = mini
    analisador = tfidf._vetorizador.build_analyzer()
    for asin, texto in textos.items():
        exp = tfidf.explicar("world of warcraft farm farming racing turbo car", asin, texto)
        esperados = {
            t["termo"]: t for t in exp["termos"]
        }
        ocorrencias = Counter(t["termo"] for t in exp["trechos"])
        doc_termos = Counter(analisador(texto))
        for termo in esperados:
            assert ocorrencias[termo] == doc_termos[termo], (asin, termo)


def test_bm25_ocorrencias_no_jogo_batem_com_trechos(bm25, mini) -> None:
    _, textos = mini
    exp = bm25.explicar("farm racing", "B0FARM001", textos["B0FARM001"])
    contagem = Counter(t["termo"] for t in exp["trechos"])
    for t in exp["termos"]:
        assert t["ocorrencias_jogo"] == contagem[t["termo"]]


def test_posicoes_validas_com_maiuscula_que_muda_de_tamanho(tmp_path: Path) -> None:
    """``"İ".lower()`` ocupa 2 caracteres: as posições precisam apontar o texto original."""
    texto = "İstanbul farm game. Farm İstanbul."
    catalogo = pd.DataFrame(
        [
            {
                "parent_asin": a,
                "titulo": "t",
                "texto": t,
                "imagem": None,
                "preco": None,
                "nota_media_treino": None,
                "n_reviews_treino": 0,
            }
            for a, t in [("B0A", texto), ("B0B", "farm game")]
        ]
    )
    catalogo.to_parquet(tmp_path / "catalogo.parquet", index=False)
    for motor in (BuscadorTFIDF(tmp_path), BuscadorBM25(tmp_path)):
        exp = motor.explicar("farm", "B0A", texto)
        assert [texto[t["inicio"] : t["fim"]] for t in exp["trechos"]] == ["farm", "Farm"]


# ---------------------------------------------------------------------------
# Artefatos reais (opcional: só roda se existirem)
# ---------------------------------------------------------------------------

_CATALOGO_REAL = config.ARTEFATOS / "catalogo.parquet"


@pytest.mark.skipif(not _CATALOGO_REAL.exists(), reason="artefatos reais ausentes")
def test_artefatos_reais_consulta_farm_top3_soma_bate_com_score() -> None:
    catalogo = pd.read_parquet(_CATALOGO_REAL, columns=["parent_asin", "texto"])
    textos = dict(zip(catalogo["parent_asin"].astype(str), catalogo["texto"].fillna("")))
    for classe in (BuscadorTFIDF, BuscadorBM25):
        motor = classe(config.ARTEFATOS)
        top = motor.buscar("farm", 3)
        assert len(top) == 3
        for r in top:
            exp = motor.explicar("farm", r.parent_asin, textos[r.parent_asin])
            assert sum(t["contribuicao"] for t in exp["termos"]) == pytest.approx(
                r.score, rel=1e-5
            )
            assert exp["trechos"]
