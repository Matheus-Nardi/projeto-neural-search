"""Explicação neural da página do jogo, com codificador falso (saco de palavras)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.busca.neural import BuscadorNeural
from src.web import explicacao_neural as en

VOCAB = ["zombie", "horror", "farm", "calm", "car"]
TEXTOS = {"A": "zombie horror", "B": "farm calm", "C": "car <b>x</b>"}


def codificar(texto: str) -> np.ndarray:
    v = np.array([texto.lower().split().count(p) for p in VOCAB], dtype=np.float32) + 0.01
    return v / np.linalg.norm(v)


class Catalogo:
    def obter_item(self, asin):
        return {"titulo": f"Jogo {asin}", "imagem": None, "texto": TEXTOS[asin], "parent_asin": asin}


@pytest.fixture
def motor(tmp_path):
    v = tmp_path / "vetores"
    v.mkdir()
    np.save(v / "bge_ft2_catalogo.npy", np.stack([codificar(t) for t in TEXTOS.values()]))
    pd.DataFrame({"id": list(TEXTOS)}).to_parquet(v / "bge_ft2_catalogo_ids.parquet")
    (v / "bge_ft2_info.json").write_text(json.dumps({"modelo": "falso"}))
    return BuscadorNeural(tmp_path, codificador=codificar, usar_qdrant=False)


def test_palavra_que_mais_aproxima_e_posicao(motor):
    d = en.explicar(motor, "zombie car", "A", TEXTOS["A"], Catalogo())
    assert d["erro"] is None and d["posicao"] == 2
    quedas = {p["texto"]: p["queda"] for p in d["partes"]}
    assert quedas["zombie"] > 0 > quedas["car"]
    assert d["principal"]["texto"] == "zombie"
    assert d["cosseno"] == pytest.approx(float(codificar("zombie car") @ codificar(TEXTOS["A"])))


def test_mapa_mais_perto_para_maior_cosseno(motor):
    d = en.explicar(motor, "zombie farm horror", "A", TEXTOS["A"], Catalogo())
    def dist(v):
        return np.hypot((v["x"] - en.LARGURA / 2) / (en.LARGURA / 2 - 100),
                        (v["y"] - en.ALTURA / 2 + 12) / (en.ALTURA / 2 - 62))
    ds = [dist(v) for v in d["vizinhos"]]
    assert ds == sorted(ds) and sum(v["atual"] for v in d["vizinhos"]) == 1


def test_consulta_longa_e_de_uma_palavra(motor):
    assert len(en.dividir_consulta("a " * 500)) <= en.MAX_PARTES
    assert en.explicar(motor, "zombie", "A", TEXTOS["A"], Catalogo())["partes"] == []


def test_trechos_preservam_o_texto():
    texto = "Short. " + "word " * 200 + "End of text."
    assert " ".join(en.dividir_texto(texto)) == " ".join(texto.split())
    assert en.dividir_texto("") == []


def test_sem_modelo_ou_sem_vetor_vira_aviso(motor, monkeypatch):
    assert en.explicar(motor, "zombie", "ZZ", "", Catalogo())["erro"]
    monkeypatch.setattr(motor, "_carregar_codificador", lambda: None)
    assert "modelo" in en.explicar(motor, "zombie", "A", "", Catalogo())["erro"]


def test_pagina_e_rota_do_bloco(motor):
    from fastapi.testclient import TestClient

    from src.contratos import RegistroBuscadores
    from src.web.main import criar_app

    registro = RegistroBuscadores()
    registro.registrar(motor)
    app = criar_app(registro=registro, carregar_modulos_busca=False)
    asin = app.state.web.catalogo.obter_populares(1)[0]["parent_asin"]
    motor.asins = np.array([asin, "B", "C"])
    with TestClient(app) as client:
        pagina = client.get(f"/jogo/{asin}?q=zombie+car&metodo=neural").text
        assert f'hx-get="/jogo/{asin}/neural?q=zombie+car"' in pagina
        assert "não explica o ranking" not in pagina
        bloco = client.get(f"/jogo/{asin}/neural", params={"q": "zombie <i>car</i>"})
        assert bloco.status_code == 200 and "<svg" in bloco.text and "Sem explicação" not in bloco.text
        assert "<i>car" not in bloco.text  # a consulta nunca vira HTML
        assert "não está disponível" not in bloco.text
        assert "Jogo não encontrado" in client.get("/jogo/NAOEXISTE/neural?q=x").text
