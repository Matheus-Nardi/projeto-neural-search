"""Testes da opção "Com reviews" na busca e nos detalhes do jogo (T17)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.busca.bm25 import BuscadorBM25
from src.busca.tfidf import BuscadorTFIDF
from src.contratos import RegistroBuscadores, Resultado
from src.web.main import criar_app
from src.web.reviews import movimento

JOGOS = [
    # asin, título, texto sem reviews, reviews anexadas, n_reviews_treino
    ("B0FARM0001", "Farm Simulator", "Farm Simulator. Grow crops and raise animals.",
     " My kids love farming with friends, the tractor is great.", 10),
    ("B0RACE0001", "Racing Pro", "Racing Pro. Fast cars on many circuits.",
     " Love the Imola track and the latest upgrade.", 5),
    ("B0RACE0002", "Imola Racer", "Imola Racer. Racing on the Imola circuit.", "", 0),
    ("B0PUZZ0001", "Puzzle Box", "Puzzle Box. Relaxing puzzles for everyone.",
     " Calm game, good for the evening.", 3),
]
CONSULTA = "love the imola track upgrade"


def _catalogo(com_reviews: bool) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "parent_asin": a,
                "titulo": t,
                "texto": texto + (rev if com_reviews else ""),
                "imagem": None,
                "preco": None,
                "nota_media_treino": 4.0 if n else None,
                "n_reviews_treino": n,
            }
            for a, t, texto, rev, n in JOGOS
        ]
    )


class _Popularidade:
    nome = "popularidade"

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        return [Resultado(a, i, 1.0) for i, (a, *_) in enumerate(JOGOS[:k], 1)]


@pytest.fixture()
def pasta(tmp_path: Path) -> Path:
    _catalogo(False).to_parquet(tmp_path / "catalogo.parquet", index=False)
    pd.DataFrame(
        [{"parent_asin": a, "n_treino": n, "posicao": i} for i, (a, *_, n) in enumerate(JOGOS, 1)]
    ).to_parquet(tmp_path / "popularidade.parquet", index=False)
    (tmp_path / "com_reviews_uteis").mkdir()
    _catalogo(True).to_parquet(tmp_path / "com_reviews_uteis" / "catalogo.parquet", index=False)
    return tmp_path


def _app(pasta: Path, *, pronto: bool = True):
    reg = RegistroBuscadores()
    reg.registrar(BuscadorBM25(pasta))
    reg.registrar(BuscadorTFIDF(pasta))
    reg.registrar(_Popularidade())
    app = criar_app(dir_artefatos=pasta, registro=reg, carregar_modulos_busca=False)
    if pronto:
        indices = app.state.web.com_reviews
        indices.iniciar("bm25")
        indices.esperar("bm25")
    return app


def _ordem(html: str) -> list[str]:
    return re.findall(r'href="/jogo/(B0\w+)\?', html)[::2]  # cada card tem 2 links


def test_sem_pasta_com_reviews_a_busca_fica_como_antes(pasta: Path) -> None:
    shutil.rmtree(pasta / "com_reviews_uteis")
    with TestClient(_app(pasta, pronto=False)) as client:
        html = client.get(f"/buscar?q={CONSULTA}&metodo=bm25&catalogo=com").text
    assert "Texto do jogo" not in html
    assert "card-mov" not in html and "catalogo=com" not in html


def test_padrao_sem_reviews_tem_controle_e_nenhum_selo(pasta: Path) -> None:
    app = _app(pasta, pronto=False)
    with TestClient(app) as client:
        html = client.get(f"/buscar?q={CONSULTA}&metodo=bm25").text
    assert "Texto do jogo" in html and "Com reviews" in html
    assert 'class="card-mov' not in html and "resumo-reviews" not in html
    assert app.state.web.com_reviews.estado("bm25") == "parado"  # nada construído à toa


def test_com_reviews_refaz_a_busca_marca_movimento_e_persiste(pasta: Path) -> None:
    com = BuscadorBM25(pasta / "com_reviews_uteis")
    esperado = [r.parent_asin for r in com.buscar(CONSULTA, 20)]
    with TestClient(_app(pasta)) as client:
        html = client.get(f"/buscar?q={CONSULTA}&metodo=bm25&catalogo=com").text

    assert _ordem(html) == esperado
    assert "card-mov mov-" in html
    assert "resumo-reviews" in html
    assert "+ " not in re.search(r'class="resumo-reviews">(.*?)</p>', html, re.S).group(1)
    # A escolha segue nos métodos, na barra do topo e nos detalhes do jogo
    assert "metodo=tfidf&amp;catalogo=com" in html
    assert '<input type="hidden" name="catalogo" value="com">' in html
    assert re.search(r'href="/jogo/B0RACE0001\?q=[^"]*catalogo=com"', html)


def test_popularidade_desabilita_a_opcao_com_motivo(pasta: Path) -> None:
    with TestClient(_app(pasta)) as client:
        html = client.get(f"/buscar?q={CONSULTA}&metodo=popularidade&catalogo=com").text
    assert "segmentado desabilitado" in html and "não lê o texto" in html
    assert 'class="card-mov' not in html
    assert "metodo=bm25&amp;catalogo=com" in html  # a escolha volta ao trocar de método
    assert not re.search(r'href="/jogo/[^"]*catalogo=com', html)


def test_enquanto_o_indice_e_construido_a_busca_tenta_de_novo(pasta: Path) -> None:
    app = _app(pasta, pronto=False)
    app.state.web.com_reviews.iniciar = lambda metodo: None  # simula índice não pronto
    with TestClient(app) as client:
        html = client.get(f"/buscar?q={CONSULTA}&metodo=bm25&catalogo=com").text
    assert "Preparando o índice com reviews" in html
    assert 'hx-trigger="every 2s"' in html


def test_detalhes_usam_o_mesmo_catalogo_da_busca(pasta: Path) -> None:
    com = BuscadorBM25(pasta / "com_reviews_uteis")
    pos = next(r.posicao for r in com.buscar(CONSULTA, 100) if r.parent_asin == "B0RACE0001")
    with TestClient(_app(pasta)) as client:
        html = client.get(f"/jogo/B0RACE0001?q={CONSULTA}&metodo=bm25&catalogo=com").text
        sem = client.get(f"/jogo/B0RACE0001?q={CONSULTA}&metodo=bm25").text

    bloco = re.search(r'id="explicacao-bm25".*?</section>', html, re.S).group(0)
    assert f"<strong>#{pos}</strong> no top 100" in bloco
    assert "Imola</mark>" in bloco  # destaque no texto com reviews
    assert "com reviews do treino" in html
    assert re.search(r'href="/buscar\?q=[^"]*catalogo=com"', html)  # voltar mantém a escolha
    assert "com reviews do treino" not in sem


def test_selo_de_movimento() -> None:
    assert movimento(2, 5, 20)["texto"] == "subiu 3"
    assert movimento(5, 2, 20)["texto"] == "caiu 3"
    assert movimento(4, 4, 20)["tipo"] == "manteve"
    assert movimento(3, 47, 20) == {"tipo": "entrou", "texto": "entrou", "titulo": "Sem reviews: #47"}
    assert movimento(3, None, 20)["titulo"] == "Sem reviews: fora do top 100"
