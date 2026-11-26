"""Testes da interface web (loja inicial, busca, HTMX, rotas e motores)."""

from __future__ import annotations

import logging
import pkgutil
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from fastapi import APIRouter
from fastapi.testclient import TestClient

from src.contratos import RegistroBuscadores, Resultado
from src.web.dependencias import coletar_caminhos_rotas
from src.web.main import criar_app
from src.web.motores import carregar_motores


class _BuscadorSimulado:
    """Implementação mínima do protocolo Buscador para testes sem fixtures."""

    def __init__(self, nome: str, asins: list[str]) -> None:
        self.nome = nome
        self._asins = asins

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        return [
            Resultado(parent_asin=asin, posicao=idx, score=round(1.0 / idx, 4))
            for idx, asin in enumerate(self._asins[:k], start=1)
        ]


def _criar_mini_artefatos_reais(pasta: Path) -> Path:
    """Cria um mini catálogo/popularidade realista sem prefixo sintético."""
    df_cat = pd.DataFrame(
        [
            {
                "parent_asin": "B0REAL0001",
                "titulo": "The Legend of Test: Breath of Code",
                "texto": "Open world action adventure game with rich exploration.",
                "imagem": "https://example.invalid/real1.jpg",
                "preco": 59.99,
                "nota_media_treino": 4.8,
                "n_reviews_treino": 420,
            },
            {
                "parent_asin": "B0REAL0002",
                "titulo": "Tactical Grid Championship",
                "texto": "Turn based strategy game without price or cover image.",
                "imagem": None,
                "preco": None,
                "nota_media_treino": None,
                "n_reviews_treino": 0,
            },
        ]
    )
    df_pop = pd.DataFrame(
        [{"parent_asin": "B0REAL0001", "n_treino": 420, "posicao": 1}]
    )
    df_cat.to_parquet(pasta / "catalogo.parquet", index=False)
    df_pop.to_parquet(pasta / "popularidade.parquet", index=False)
    return pasta


def test_pagina_inicial_com_fixtures_mostra_populares_e_aviso_teste(dir_fixtures: Path) -> None:
    app = criar_app(
        dir_artefatos=dir_fixtures,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )
    pop_df = pd.read_parquet(dir_fixtures / "popularidade.parquet").sort_values("posicao")
    primeiro_asin = str(pop_df.iloc[0]["parent_asin"])

    with TestClient(app) as client:
        resp = client.get("/?limite=12")

    assert resp.status_code == 200
    html = resp.text
    assert "Amazontins" in html
    assert "Demo acadêmica" in html
    assert "dados de teste" in html.lower()
    assert f"https://www.amazon.com/dp/{primeiro_asin}" in html
    assert "Sem imagem no catálogo" in html
    assert "Preço não informado" in html

    # Garante que a marca Amazon não apareça fora dos links externos dos produtos
    html_sem_links = re.sub(r"https://www\.amazon\.com/dp/[A-Za-z0-9]+", "", html)
    # "Amazontins" é o nome próprio da loja (Tocantins/UNITINS); só ele é liberado
    assert "amazon" not in html_sem_links.lower().replace("amazontins", "")


def test_pagina_inicial_usa_popularidade_real_quando_existe(tmp_path: Path) -> None:
    pasta = _criar_mini_artefatos_reais(tmp_path)
    app = criar_app(
        dir_artefatos=pasta,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp = client.get("/")

    assert resp.status_code == 200
    html = resp.text
    assert "The Legend of Test: Breath of Code" in html
    assert "Vitrine inicial com popularidade real do treino" in html
    # Como nenhum motor real foi registrado, o aviso de dados de teste continua visível
    assert "dados de teste" in html.lower()


def test_busca_com_motor_real_em_dados_reais_omite_aviso_teste(tmp_path: Path) -> None:
    pasta = _criar_mini_artefatos_reais(tmp_path)
    reg = RegistroBuscadores()
    reg.registrar(_BuscadorSimulado("bm25", ["B0REAL0001", "B0REAL0002"]))

    app = criar_app(
        dir_artefatos=pasta,
        registro=reg,
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp = client.get("/buscar?q=adventure&metodo=bm25")

    assert resp.status_code == 200
    html = resp.text
    assert "The Legend of Test: Breath of Code" in html
    assert "Tactical Grid Championship" in html
    assert "Tempo da busca:" in html
    assert "https://www.amazon.com/dp/B0REAL0001" in html
    assert "Preço não informado" in html
    assert "dados de teste" not in html.lower()


def test_busca_motor_falso_e_htmx(dir_fixtures: Path) -> None:
    app = criar_app(
        dir_artefatos=dir_fixtures,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp_vazia = client.get("/buscar")
        assert resp_vazia.status_code == 200
        assert "Buscar jogos por descrição ou review" in resp_vazia.text

        resp_completa = client.get("/buscar?q=rpg+quests&metodo=demo_falso&k=5")
        assert resp_completa.status_code == 200
        assert "<!DOCTYPE html>" in resp_completa.text
        assert "Tempo da busca:" in resp_completa.text
        assert "dados de teste" in resp_completa.text.lower()
        assert "https://www.amazon.com/dp/B00GAME" in resp_completa.text

        resp_htmx = client.get(
            "/buscar?q=racing+drift&metodo=demo_falso&k=4",
            headers={"HX-Request": "true"},
        )
        assert resp_htmx.status_code == 200
        assert "<!DOCTYPE html>" not in resp_htmx.text
        assert 'id="resultados-busca"' in resp_htmx.text
        assert "Tempo da busca:" in resp_htmx.text

        resp_invalido = client.get("/buscar?q=rpg&metodo=nao_existe")
        assert resp_invalido.status_code == 200
        assert "Motor indisponível:" in resp_invalido.text


def test_arquivos_estaticos_e_saude(dir_fixtures: Path) -> None:
    app = criar_app(
        dir_artefatos=dir_fixtures,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp_htmx = client.get("/static/htmx.min.js")
        resp_css = client.get("/static/style.css")
        resp_saude = client.get("/saude")

    assert resp_htmx.status_code == 200
    assert "htmx" in resp_htmx.text
    assert resp_css.status_code == 200
    assert "--amz-nav-dark" in resp_css.text

    assert resp_saude.status_code == 200
    dados = resp_saude.json()
    assert dados["status"] == "ok"
    assert dados["usando_motor_falso"] is True
    assert dados["dados_sinteticos"] is True
    assert "demo_falso" in dados["motores"]


def test_diretorio_vazio_faz_fallback_sem_gravar_em_disco(tmp_path: Path) -> None:
    app = criar_app(
        dir_artefatos=tmp_path,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp = client.get("/")

    assert resp.status_code == 200
    assert "dados de teste" in resp.text.lower()
    assert list(tmp_path.iterdir()) == []


def test_carregar_motores_tolera_modulos_ausentes_ou_com_erro(
    monkeypatch, caplog, tmp_path: Path
) -> None:
    reg = RegistroBuscadores()

    def fake_descobrir() -> list[str]:
        return ["quebrado_import", "quebrado_reg", "valido"]

    def fake_import(caminho: str):
        if caminho.endswith(".quebrado_import"):
            raise ImportError("dependência ausente")
        if caminho.endswith(".quebrado_reg"):
            def _falhar(_dir):
                raise RuntimeError("índice corrompido")

            return SimpleNamespace(registrar=_falhar)
        if caminho.endswith(".valido"):
            def _registrar(_dir):
                reg.registrar(_BuscadorSimulado("valido", ["B0REAL0001"]))

            return SimpleNamespace(registrar=_registrar)
        raise ImportError(caminho)

    monkeypatch.setattr("src.web.motores._descobrir_modulos_busca", fake_descobrir)
    monkeypatch.setattr("src.web.motores.importlib.import_module", fake_import)

    with caplog.at_level(logging.ERROR):
        gerente = carregar_motores(tmp_path, registro=reg, carregar_modulos_busca=True)

    assert reg.listar() == ["valido"]
    assert not gerente.usando_motor_falso
    assert "quebrado_import" in gerente.erros_carregamento
    assert "quebrado_reg" in gerente.erros_carregamento
    assert "Falha ao importar" in caplog.text
    assert "Falha ao registrar" in caplog.text


def test_incluir_rotas_automaticas_carrega_extra_e_tolera_erro(
    monkeypatch, caplog, dir_fixtures: Path
) -> None:
    rota_extra = APIRouter()

    @rota_extra.get("/rota-extra-teste")
    def _ping():
        return {"ok": True}

    @rota_extra.get("/metricas")
    def _metricas():
        return {"ok": True}

    def fake_iter(_path):
        return [
            pkgutil.ModuleInfo(None, "loja", False),
            pkgutil.ModuleInfo(None, "extra_ok", False),
            pkgutil.ModuleInfo(None, "extra_quebrada", False),
        ]

    import importlib

    import_original = importlib.import_module

    def fake_import(caminho: str):
        if caminho == "src.web.rotas.extra_ok":
            return SimpleNamespace(router=rota_extra)
        if caminho == "src.web.rotas.extra_quebrada":
            raise RuntimeError("erro proposital de rota")
        return import_original(caminho)

    monkeypatch.setattr("src.web.main.pkgutil.iter_modules", fake_iter)
    monkeypatch.setattr("src.web.main.importlib.import_module", fake_import)

    app = criar_app(
        dir_artefatos=dir_fixtures,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )
    assert "/rota-extra-teste" in coletar_caminhos_rotas(app.routes)
    assert "Erro ao importar módulo de rotas src.web.rotas.extra_quebrada." in caplog.text

    with TestClient(app) as client:
        assert client.get("/rota-extra-teste").json() == {"ok": True}
        resp_home = client.get("/")
        assert resp_home.status_code == 200
        assert 'href="/metricas"' in resp_home.text


def test_selo_categoria_suspeita_na_loja_e_busca_sem_remover_itens(tmp_path: Path) -> None:
    pasta = _criar_mini_artefatos_reais(tmp_path)
    df_susp = pd.DataFrame(
        [
            {
                "parent_asin": "B0REAL0001",
                "motivo": "main_category=Books",
                "origem": "regra",
            }
        ]
    )
    df_susp.to_parquet(pasta / "itens_suspeitos.parquet", index=False)

    reg = RegistroBuscadores()
    reg.registrar(_BuscadorSimulado("bm25", ["B0REAL0001", "B0REAL0002"]))
    app = criar_app(
        dir_artefatos=pasta,
        registro=reg,
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp_home = client.get("/")
        resp_busca = client.get("/buscar?q=adventure&metodo=bm25")

    assert resp_home.status_code == 200
    assert "The Legend of Test: Breath of Code" in resp_home.text
    assert resp_home.text.count("categoria suspeita") == 1
    assert "main_category=Books" in resp_home.text

    assert resp_busca.status_code == 200
    # Nenhum item é removido: ambos aparecem na busca, mas só B0REAL0001 recebe o selo
    assert "The Legend of Test: Breath of Code" in resp_busca.text
    assert "Tactical Grid Championship" in resp_busca.text
    assert resp_busca.text.count("categoria suspeita") == 1


def test_loja_funciona_normalmente_sem_arquivo_de_suspeitos(tmp_path: Path) -> None:
    pasta = _criar_mini_artefatos_reais(tmp_path)
    assert not (pasta / "itens_suspeitos.parquet").exists()

    reg = RegistroBuscadores()
    reg.registrar(_BuscadorSimulado("bm25", ["B0REAL0001", "B0REAL0002"]))
    app = criar_app(
        dir_artefatos=pasta,
        registro=reg,
        carregar_modulos_busca=False,
    )

    with TestClient(app) as client:
        resp_home = client.get("/")
        resp_busca = client.get("/buscar?q=adventure&metodo=bm25")

    assert resp_home.status_code == 200
    assert "The Legend of Test: Breath of Code" in resp_home.text
    assert "categoria suspeita" not in resp_home.text

    assert resp_busca.status_code == 200
    assert "Tactical Grid Championship" in resp_busca.text
    assert "categoria suspeita" not in resp_busca.text
    # A web só lê: não cria arquivo de suspeitos em disco
    assert not (pasta / "itens_suspeitos.parquet").exists()
