"""Testes para src/contratos.py (Resultado, Buscador, registro e validação de esquemas)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.contratos import (
    ESQUEMAS,
    Buscador,
    ErroContrato,
    RegistroBuscadores,
    Resultado,
    limpar_registro,
    listar_buscadores,
    obter_buscador,
    registrar_buscador,
    remover_buscador,
    validar_dataframe,
    validar_vetores,
)


class _BuscadorFalso:
    def __init__(self, nome: str = "falso") -> None:
        self.nome = nome

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        return [
            Resultado(parent_asin=f"B00{i}", posicao=i, score=1.0 / i)
            for i in range(1, k + 1)
        ]


def test_resultado_e_protocolo_buscador() -> None:
    buscador = _BuscadorFalso("bm25_teste")
    assert isinstance(buscador, Buscador)

    res = buscador.buscar("rpg", k=2)
    assert len(res) == 2
    assert res[0] == Resultado(parent_asin="B001", posicao=1, score=1.0)


def test_registro_buscadores_ciclo_de_vida() -> None:
    reg = RegistroBuscadores()
    b1 = _BuscadorFalso("pop")
    b2 = _BuscadorFalso("bm25")

    reg.registrar(b1)
    reg.registrar(b2)
    assert reg.listar() == ["bm25", "pop"]
    assert "pop" in reg
    assert len(reg) == 2
    assert reg.obter("pop") is b1

    with pytest.raises(ValueError, match="Já existe"):
        reg.registrar(_BuscadorFalso("pop"))

    novo_pop = _BuscadorFalso("pop")
    reg.registrar(novo_pop, substituir=True)
    assert reg.obter("pop") is novo_pop

    reg.remover("pop")
    assert "pop" not in reg

    with pytest.raises(KeyError, match="não encontrado"):
        reg.obter("inexistente")

    reg.limpar()
    assert len(reg) == 0


def test_registro_rejeita_objeto_invalido_e_nome_vazio() -> None:
    reg = RegistroBuscadores()
    with pytest.raises(ErroContrato):
        reg.registrar(object())  # type: ignore[arg-type]

    with pytest.raises(ErroContrato):
        reg.registrar(_BuscadorFalso("   "))


def test_atalhos_registro_global() -> None:
    limpar_registro()
    try:
        registrar_buscador(_BuscadorFalso("global_a"))
        assert listar_buscadores() == ["global_a"]
        assert obter_buscador("global_a").nome == "global_a"
        remover_buscador("global_a")
        assert listar_buscadores() == []
    finally:
        limpar_registro()


def test_esquemas_obrigatorios_presentes() -> None:
    esperados = {
        "catalogo",
        "consultas",
        "popularidade",
        "resultados",
        "vetores_ids",
        "metricas",
        "ann",
    }
    assert esperados.issubset(set(ESQUEMAS))


def test_validar_dataframe_erros_comuns() -> None:
    # Coluna faltando
    df_incompleto = pd.DataFrame({"parent_asin": ["A1"], "n_treino": [10]})
    with pytest.raises(ErroContrato, match="Colunas faltando"):
        validar_dataframe(df_incompleto, "popularidade")

    # Coluna extra
    df_extra = pd.DataFrame(
        {"parent_asin": ["A1"], "n_treino": [10], "posicao": [1], "sobra": [0]}
    )
    with pytest.raises(ErroContrato, match="Colunas extras"):
        validar_dataframe(df_extra, "popularidade")
    # Permitindo extras explicitamente
    validar_dataframe(df_extra, "popularidade", permitir_extras=True)

    # Nulo em coluna obrigatória
    df_nulo = pd.DataFrame(
        {"parent_asin": [None], "n_treino": [10], "posicao": [1]}
    )
    with pytest.raises(ErroContrato, match="não aceita nulos"):
        validar_dataframe(df_nulo, "popularidade")

    # Chave única duplicada
    df_dup = pd.DataFrame(
        {"parent_asin": ["A1", "A1"], "n_treino": [10, 5], "posicao": [1, 2]}
    )
    with pytest.raises(ErroContrato, match="duplicado"):
        validar_dataframe(df_dup, "popularidade")

    # Tipo incompatível (bool em coluna int)
    df_tipo = pd.DataFrame(
        {"parent_asin": ["A1"], "n_treino": [True], "posicao": [1]}
    )
    with pytest.raises(ErroContrato, match="esperado 'int'"):
        validar_dataframe(df_tipo, "popularidade")

    # Intervalo violado (posicao fora de 1..100 em resultados)
    df_pos = pd.DataFrame(
        {"query_id": ["q1"], "parent_asin": ["A1"], "posicao": [101], "score": [0.5]}
    )
    with pytest.raises(ErroContrato, match="acima do máximo"):
        validar_dataframe(df_pos, "resultados")


def test_validar_dataframe_aceita_nulos_em_colunas_opcionais() -> None:
    df_cat = pd.DataFrame(
        {
            "parent_asin": ["A1", "A2"],
            "titulo": ["Jogo 1", "Jogo 2"],
            "texto": ["Texto 1", "Texto 2"],
            "imagem": [None, None],
            "preco": [None, None],
            "nota_media_treino": [None, None],
            "n_reviews_treino": [0, 0],
        }
    )
    validar_dataframe(df_cat, "catalogo")


def test_validar_vetores_valido_e_erros() -> None:
    mat = np.ones((3, 8), dtype=np.float32)
    ids = pd.DataFrame({"id": ["A1", "A2", "A3"]})
    validar_vetores(mat, ids)

    # Dtype errado (float64)
    with pytest.raises(ErroContrato, match="float32"):
        validar_vetores(mat.astype(np.float64), ids)

    # Quantidade de linhas divergente
    with pytest.raises(ErroContrato, match="Quantidade de linhas diverge"):
        validar_vetores(mat[:2], ids)

    # Dimensão errada (1D)
    with pytest.raises(ErroContrato, match="2 dimensões"):
        validar_vetores(np.ones(3, dtype=np.float32), ids)

    # Valor NaN
    mat_nan = mat.copy()
    mat_nan[0, 0] = np.nan
    with pytest.raises(ErroContrato, match="NaN ou infinitos"):
        validar_vetores(mat_nan, ids)
