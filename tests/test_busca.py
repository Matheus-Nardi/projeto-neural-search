"""Testes dos motores de busca (popularidade, TF-IDF, BM25) e geração de resultados (T02)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.avaliacao.avaliar import avaliar_split
from src.busca import bm25, gerar_resultados, popularidade, tfidf
from src.contratos import REGISTRO, Buscador, limpar_registro, validar_parquet
from tests.fixtures.gerar import gerar_todos


@pytest.fixture(autouse=True)
def _limpar_estado_global():
    """Isola o registro global e caches entre testes."""
    limpar_registro()
    popularidade._CACHE.clear()
    tfidf._CACHE.clear()
    bm25._CACHE.clear()
    yield
    limpar_registro()
    popularidade._CACHE.clear()
    tfidf._CACHE.clear()
    bm25._CACHE.clear()


def _criar_mini_base(pasta: Path) -> Path:
    """Cria base sintética mínima com empate proposital e fora de ordem."""
    pasta.mkdir(parents=True, exist_ok=True)

    # B00Z aparece ANTES de B00A no arquivo, mas têm texto idêntico:
    # o desempate determinístico deve sempre colocar B00A antes de B00Z.
    catalogo = pd.DataFrame(
        [
            {
                "parent_asin": "B00Z",
                "titulo": "Dragon Quest Clone",
                "texto": "dragon sword magic adventure fantasy",
                "imagem": None,
                "preco": 29.99,
                "nota_media_treino": 4.5,
                "n_reviews_treino": 10,
            },
            {
                "parent_asin": "B00A",
                "titulo": "Dragon Quest Original",
                "texto": "dragon sword magic adventure fantasy",
                "imagem": None,
                "preco": 39.99,
                "nota_media_treino": 4.8,
                "n_reviews_treino": 10,
            },
            {
                "parent_asin": "B00M",
                "titulo": "Turbo Drift Racing",
                "texto": "car racing turbo drift circuit speed",
                "imagem": None,
                "preco": 19.99,
                "nota_media_treino": 4.2,
                "n_reviews_treino": 25,
            },
            {
                "parent_asin": "B00N",
                "titulo": "Space Puzzle Zero",
                "texto": "space puzzle galaxy logic orbit",
                "imagem": None,
                "preco": 9.99,
                "nota_media_treino": None,
                "n_reviews_treino": 0,
            },
        ]
    )
    catalogo.to_parquet(pasta / "catalogo.parquet", index=False)

    pop = pd.DataFrame(
        [
            {"parent_asin": "B00M", "n_treino": 25, "posicao": 1},
            {"parent_asin": "B00Z", "n_treino": 10, "posicao": 2},
            {"parent_asin": "B00A", "n_treino": 10, "posicao": 3},
        ]
    )
    pop.to_parquet(pasta / "popularidade.parquet", index=False)
    return pasta


def test_importar_nao_registra_nem_carrega() -> None:
    """Importar os módulos de busca não deve popular REGISTRO nem caches."""
    assert len(REGISTRO) == 0
    assert len(popularidade._CACHE) == 0
    assert len(tfidf._CACHE) == 0
    assert len(bm25._CACHE) == 0


@pytest.mark.parametrize(
    ("modulo", "nome_esperado"),
    [
        (popularidade, "popularidade"),
        (tfidf, "tfidf"),
        (bm25, "bm25"),
    ],
)
def test_registrar_carrega_uma_unica_vez(
    dir_fixtures: Path,
    modulo,
    nome_esperado: str,
) -> None:
    """registrar() registra o Buscador com o nome oficial e reaproveita a instância."""
    modulo.registrar(dir_fixtures)
    assert nome_esperado in REGISTRO

    instancia_1 = REGISTRO.obter(nome_esperado)
    assert isinstance(instancia_1, Buscador)
    assert instancia_1.nome == nome_esperado

    # Segunda chamada com o mesmo diretório não reconstrói o índice
    modulo.registrar(dir_fixtures)
    instancia_2 = REGISTRO.obter(nome_esperado)
    assert instancia_2 is instancia_1


def test_popularidade_ignora_consulta_e_desempata(tmp_path: Path) -> None:
    """Popularidade devolve sempre o mesmo ranking com desempate por parent_asin."""
    base = _criar_mini_base(tmp_path / "mini")
    popularidade.registrar(base)
    motor = REGISTRO.obter("popularidade")

    r1 = motor.buscar("dragon sword", k=4)
    r2 = motor.buscar("texto completamente diferente", k=4)
    r3 = motor.buscar("", k=4)

    assert r1 == r2 == r3
    assert [r.parent_asin for r in r1] == ["B00M", "B00A", "B00Z", "B00N"]
    assert [r.posicao for r in r1] == [1, 2, 3, 4]
    assert [r.score for r in r1] == [25.0, 10.0, 10.0, 0.0]
    assert motor.buscar("qualquer", k=0) == []


@pytest.mark.parametrize(
    "fabrica_motor",
    [
        lambda pasta: tfidf.BuscadorTFIDF(pasta, min_df=1),
        lambda pasta: bm25.BuscadorBM25(pasta),
    ],
    ids=["BuscadorTFIDF", "BuscadorBM25"],
)
def test_lexicos_relevancia_desempate_e_borda(tmp_path: Path, fabrica_motor) -> None:
    """TF-IDF e BM25 recuperam o jogo certo, desempatam por parent_asin e tratam vazios."""
    base = _criar_mini_base(tmp_path / "mini")
    motor = fabrica_motor(base)

    # Consulta específica de corrida deve trazer B00M em 1º
    res_corrida = motor.buscar("car racing drift circuit", k=3)
    assert len(res_corrida) == 1
    assert res_corrida[0].parent_asin == "B00M"
    assert res_corrida[0].posicao == 1
    assert res_corrida[0].score > 0.0

    # Empate exato entre B00A e B00Z (mesmo texto): B00A sempre vence, inclusive em k=1
    res_empate = motor.buscar("dragon sword magic", k=2)
    assert [r.parent_asin for r in res_empate] == ["B00A", "B00Z"]
    assert res_empate[0].score == pytest.approx(res_empate[1].score)

    res_fronteira = motor.buscar("dragon sword magic", k=1)
    assert [r.parent_asin for r in res_fronteira] == ["B00A"]

    # Casos de borda: vazia, só stopwords, termo inexistente e k <= 0
    assert motor.buscar("", k=5) == []
    assert motor.buscar("   ", k=5) == []
    assert motor.buscar("the and or of", k=5) == []
    assert motor.buscar("termoinexistente999", k=5) == []
    assert motor.buscar("dragon", k=0) == []


def test_tfidf_buscar_lote_identico_ao_unitario(dir_fixtures: Path) -> None:
    """Busca em lote do TF-IDF deve produzir resultados idênticos à busca unitária."""
    motor = tfidf.BuscadorTFIDF(dir_fixtures)
    consultas = pd.read_parquet(dir_fixtures / "consultas_val.parquet")["texto"].tolist()
    consultas_teste = consultas[:10] + ["", "the and of", "termoinexistente999"]

    lote = motor.buscar_lote(consultas_teste, k=10, tamanho_lote=4)
    unitario = [motor.buscar(c, k=10) for c in consultas_teste]

    for res_lote, res_unit in zip(lote, unitario, strict=True):
        assert [r.parent_asin for r in res_lote] == [r.parent_asin for r in res_unit]
        assert [r.posicao for r in res_lote] == [r.posicao for r in res_unit]
        for a, b in zip(res_lote, res_unit, strict=True):
            assert a.score == pytest.approx(b.score, abs=1e-6)


def test_gerar_resultados_cli_e_integracao_avaliacao(tmp_path: Path) -> None:
    """CLI gera resultados válidos e determinísticos para os 3 métodos e integra com T03."""
    pasta = tmp_path / "artefatos"
    gerar_todos(pasta, n_jogos=40, n_consultas=15, seed=7)
    # Remove resultados pré-fabricados dos fixtures para testar só os gerados pela T02
    for arq in (pasta / "resultados").glob("*.parquet"):
        arq.unlink()

    for metodo in ("popularidade", "tfidf", "bm25"):
        codigo = gerar_resultados.main(
            ["--metodo", metodo, "--split", "val", "--artefatos", str(pasta)]
        )
        assert codigo == 0
        caminho = pasta / "resultados" / f"{metodo}_val.parquet"
        df1 = validar_parquet(caminho, "resultados")
        assert not df1.empty
        assert df1["posicao"].between(1, 100).all()

        # Reexecução deve gerar o mesmo resultado exato (determinismo)
        gerar_resultados.gerar_resultados(metodo, "val", dir_artefatos=pasta)
        df2 = validar_parquet(caminho, "resultados")
        pd.testing.assert_frame_equal(df1, df2)

    # Integração com T03: avalia os 3 métodos gerados sem erros de contrato
    df_metricas = avaliar_split(
        "val",
        dir_artefatos=pasta,
        n_bootstrap=50,
        salvar=True,
        sobrescrever=True,
    )
    assert set(df_metricas["metodo"].unique()) == {"popularidade", "tfidf", "bm25"}
    # No conjunto sintético, os métodos léxicos devem superar popularidade em Recall@10
    rec10 = df_metricas[
        (df_metricas["segmento"] == "todos")
        & (df_metricas["metrica"] == "recall")
        & (df_metricas["k"] == 10)
    ].set_index("metodo")["valor"]
    assert rec10["tfidf"] > rec10["popularidade"]
    assert rec10["bm25"] > rec10["popularidade"]
