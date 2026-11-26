"""Testes de validação dos fixtures sintéticos contra todos os contratos."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.contratos import validar_parquet, validar_vetores


def test_todos_os_fixtures_validam_nos_esquemas(dir_fixtures: Path) -> None:
    catalogo = validar_parquet(dir_fixtures / "catalogo.parquet", "catalogo")
    popularidade = validar_parquet(dir_fixtures / "popularidade.parquet", "popularidade")
    val = validar_parquet(dir_fixtures / "consultas_val.parquet", "consultas")
    test = validar_parquet(dir_fixtures / "consultas_test.parquet", "consultas")
    metricas = validar_parquet(dir_fixtures / "metricas.parquet", "metricas")
    ann = validar_parquet(dir_fixtures / "ann.parquet", "ann")

    assert len(catalogo) == 50
    assert len(val) == 20
    assert len(test) == 20
    assert not popularidade.empty
    assert not metricas.empty
    assert not ann.empty

    for metodo in ("popularidade", "bm25"):
        for split in ("val", "test"):
            df_res = validar_parquet(
                dir_fixtures / "resultados" / f"{metodo}_{split}.parquet",
                "resultados",
            )
            assert len(df_res) == 20 * 50

    for parte, esperado_n in (("catalogo", 50), ("val", 20), ("test", 20)):
        arq_npy = dir_fixtures / "vetores" / f"sintetico_{parte}.npy"
        arq_ids = dir_fixtures / "vetores" / f"sintetico_{parte}_ids.parquet"
        validar_vetores(arq_npy, arq_ids)
        arr = np.load(arq_npy)
        assert arr.shape == (esperado_n, 16)
        assert arr.dtype == np.float32


def test_invariantes_de_dominio_dos_fixtures(dir_fixtures: Path) -> None:
    catalogo = pd.read_parquet(dir_fixtures / "catalogo.parquet")
    popularidade = pd.read_parquet(dir_fixtures / "popularidade.parquet")
    val = pd.read_parquet(dir_fixtures / "consultas_val.parquet")
    test = pd.read_parquet(dir_fixtures / "consultas_test.parquet")

    asins_catalogo = set(catalogo["parent_asin"])
    assert set(popularidade["parent_asin"]).issubset(asins_catalogo)
    assert set(val["parent_asin"]).issubset(asins_catalogo)
    assert set(test["parent_asin"]).issubset(asins_catalogo)

    # Tamanho mínimo e notas das consultas
    assert (val["texto"].str.len() >= config.TAMANHO_MIN_CONSULTA).all()
    assert (test["texto"].str.len() >= config.TAMANHO_MIN_CONSULTA).all()
    assert set(val["nota"]).issubset({4, 5})
    assert set(test["nota"]).issubset({4, 5})

    # Janelas temporais oficiais
    assert ((val["timestamp"] >= config.TS_FIM_TREINO) & (val["timestamp"] < config.TS_FIM_VAL)).all()
    assert ((test["timestamp"] >= config.TS_FIM_VAL) & (test["timestamp"] < config.TS_FIM_TESTE)).all()

    # Cobertura de segmentos (itens novos/conhecidos e com/sem título)
    assert val["item_novo"].any() and (~val["item_novo"]).any()
    assert val["cita_titulo"].any() and (~val["cita_titulo"]).any()

    # Cobertura de campos opcionais nulos no catálogo
    assert catalogo["imagem"].isna().any()
    assert catalogo["preco"].isna().any()
    assert catalogo["nota_media_treino"].isna().any()


def test_cli_gerador_de_fixtures(tmp_path: Path) -> None:
    saida = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "tests.fixtures.gerar", "--saida", str(saida)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Fixtures gerados" in proc.stdout
    validar_parquet(saida / "catalogo.parquet", "catalogo")
    validar_vetores(
        saida / "vetores" / "sintetico_catalogo.npy",
        saida / "vetores" / "sintetico_catalogo_ids.parquet",
    )
