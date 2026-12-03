"""Testes do motor neural da web (T06) com vetores sintéticos e codificador falso (sem modelo nem Qdrant)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.busca import neural
from src.contratos import RegistroBuscadores


def _artefatos(tmp_path, n=6, dim=4):
    v = tmp_path / "vetores"
    v.mkdir()
    rng = np.random.default_rng(0)
    m = rng.normal(size=(n, dim)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    np.save(v / "bge_ft2_catalogo.npy", m)
    pd.DataFrame({"id": [f"J{i}" for i in range(n)]}).to_parquet(v / "bge_ft2_catalogo_ids.parquet")
    (v / "bge_ft2_info.json").write_text(json.dumps({"modelo": "falso", "max_tokens": 2048}))
    return m


def test_busca_exata_ordena_por_cosseno(tmp_path):
    m = _artefatos(tmp_path)
    q = m[3] + 0.01 * m[1]
    q /= np.linalg.norm(q)
    b = neural.BuscadorNeural(tmp_path, codificador=lambda _: q, usar_qdrant=False)
    r = b.buscar("qualquer texto", 3)
    esperado = np.argsort(-(m @ q))[:3]
    assert [x.parent_asin for x in r] == [f"J{i}" for i in esperado]
    assert [x.posicao for x in r] == [1, 2, 3]
    assert r[0].parent_asin == "J3" and b.ultima_origem == "exata"
    assert r[0].score == pytest.approx(float(m[3] @ q), rel=1e-6)


def test_empate_desfeito_por_parent_asin(tmp_path):
    _artefatos(tmp_path)
    b = neural.BuscadorNeural(tmp_path, codificador=lambda _: np.zeros(4, np.float32), usar_qdrant=False)
    assert [x.parent_asin for x in b.buscar("x", 6)] == [f"J{i}" for i in range(6)]


def test_consulta_vazia_e_k_zero(tmp_path):
    _artefatos(tmp_path)
    b = neural.BuscadorNeural(tmp_path, codificador=lambda _: np.ones(4, np.float32) / 2, usar_qdrant=False)
    assert b.buscar("   ", 5) == [] and b.buscar("x", 0) == []


def test_sem_modelo_usa_resultados_precalculados(tmp_path, monkeypatch):
    _artefatos(tmp_path)
    (tmp_path / "resultados").mkdir()
    pd.DataFrame({"query_id": ["q1", "q1"], "parent_asin": ["J2", "J5"], "posicao": [1, 2], "score": [0.9, 0.8]}).to_parquet(
        tmp_path / "resultados" / "bge_ft2_val.parquet")
    pd.DataFrame({"query_id": ["q1"], "texto": ["ótimo jogo"]}).to_parquet(tmp_path / "consultas_val.parquet")
    b = neural.BuscadorNeural(tmp_path, usar_qdrant=False)
    monkeypatch.setattr(b, "_carregar_codificador", lambda: None)
    assert [x.parent_asin for x in b.buscar("ótimo jogo", 5)] == ["J2", "J5"]
    assert b.buscar("texto livre", 5) == [] and b.ultima_origem == "pre-calculado"


def test_registrar_sem_vetores_nao_registra(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURAL_PRECARREGAR", "0")
    reg = RegistroBuscadores()
    monkeypatch.setattr(neural, "REGISTRO", reg)
    neural.registrar(tmp_path)
    assert len(reg) == 0
    _artefatos(tmp_path)
    neural.registrar(tmp_path)
    assert "neural" in reg


def test_jogos_sem_titulo_ficam_fora_da_demo(tmp_path):
    m = _artefatos(tmp_path)
    pd.DataFrame({"parent_asin": [f"J{i}" for i in range(6)], "titulo": ["", "B", "C", "D", "E", "F"]}).to_parquet(
        tmp_path / "catalogo.parquet")
    b = neural.BuscadorNeural(tmp_path, codificador=lambda _: m[0], usar_qdrant=False)
    r = b.buscar("x", 3)
    assert "J0" not in [x.parent_asin for x in r] and [x.posicao for x in r] == [1, 2, 3]
