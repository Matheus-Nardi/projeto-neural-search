"""Testes da página /experimentos com artefatos sintéticos."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.contratos import RegistroBuscadores
from src.web.main import criar_app
from tests.test_web_metricas import _criar_catalogo_minimo


def _app(pasta: Path):
    return criar_app(dir_artefatos=pasta, registro=RegistroBuscadores(), carregar_modulos_busca=False)


def _rodada(rid: str, r100: float, ndcg: float, **extra) -> dict:
    base = {"id": rid, "recall@100": r100, "ndcg@10": ndcg, "recall@100_novo": r100 - .01,
            "recall@100_conhecido": r100 + .01, "recall@100_proj_teste": r100,
            "dif_F2_recall@100": r100 - .629, "dif_F2_recall@100_inf": r100 - .632, "dif_F2_recall@100_sup": r100 - .626,
            "dif_F2_ndcg@10": ndcg - .289}
    return base | extra


def test_sem_resultados_mostra_aviso(tmp_path: Path) -> None:
    _criar_catalogo_minimo(tmp_path)
    with TestClient(_app(tmp_path)) as c:
        r = c.get("/experimentos")
    assert r.status_code == 200
    assert "ainda não foram gerados" in r.text


def test_com_rodadas_mostra_tabela_trajetoria_e_grade(tmp_path: Path) -> None:
    _criar_catalogo_minimo(tmp_path)
    (tmp_path / "variacoes").mkdir()
    pd.DataFrame([_rodada("B1", .381, .132), _rodada("N0", .300, .110), _rodada("FT-A", .518, .193),
                  _rodada("FT-F2", .629, .289), _rodada("HX-B1-FT-F2", .629, .293)]).to_csv(
        tmp_path / "variacoes" / "rodadas.csv", index=False)
    with TestClient(_app(tmp_path)) as c:
        r = c.get("/experimentos")
    assert r.status_code == 200
    t = r.text
    assert "Do neural original ao neural ajustado" in t and "0,629" in t and "0,381" in t
    assert "referência" in t                      # o BM25 é a base das comparações
    assert "melhorou (+0,329)" in t and "sobre Neural original" in t   # ajuste fino contra o modelo base
    assert "piorou (−0,081)" in t                 # neural original contra o BM25, com sinal de menos tipográfico
    assert "Híbridos: cada BM25" in t
    assert "F2" not in t                           # nomes internos não aparecem na tela
    assert "Reranker" not in t.split("Híbridos: cada BM25")[1]   # sem arquivos do reranker, a seção some
