"""Testes da interface web (loja inicial, busca, HTMX, rotas e motores)."""

from __future__ import annotations

import logging
import pkgutil
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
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
    assert f'href="/jogo/{primeiro_asin}"' in html
    assert "Ver detalhes" in html
    assert "Sem imagem no catálogo" in html
    assert "Preço não informado" in html

    # A interface não redireciona mais para a Amazon (nem há link externo de produto)
    # "Amazontins" é o nome próprio da loja (Tocantins/UNITINS); só ele é liberado
    assert "amazon" not in html.lower().replace("amazontins", "")
    assert "Ver produto" not in html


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
    assert 'href="/jogo/B0REAL0001?q=adventure&amp;metodo=bm25"' in html
    assert "amazon.com" not in html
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
        assert 'href="/jogo/B00GAME' in resp_completa.text
        assert "amazon.com" not in resp_completa.text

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


# ---------------------------------------------------------------------------
# T14 — página de detalhes do jogo com a explicação do TF-IDF e do BM25
# ---------------------------------------------------------------------------

from src.busca.bm25 import BuscadorBM25  # noqa: E402
from src.busca.tfidf import BuscadorTFIDF  # noqa: E402
from src.web.explicacao import link_jogo, renderizar_destaque  # noqa: E402

TEXTO_FARM = "Farm Simulator. Farming game: farm animals and grow crops on your farm."
TEXTO_XSS = 'Harvest Farm <img src=x onerror=alert(1)> & "aspas". Relaxing farming adventure.'


def _criar_catalogo_detalhes(pasta: Path) -> Path:
    linhas = [
        ("B0FARM0001", "Farm Simulator", TEXTO_FARM, 4.5, 120, 29.9),
        ("B0FARM0002", "Harvest Farm", TEXTO_XSS, None, 0, None),
        ("B0WOW00001", "World of Warcraft Legion", "World of Warcraft Legion. Online RPG game.", 4.0, 50, 19.9),
        ("B0WOW00002", "World of Warcraft Classic", "World of Warcraft Classic. Online RPG with raids.", 4.2, 30, 9.9),
        ("B0RACE0001", "Turbo Racing", "Turbo Racing. Car racing circuit.", 3.9, 10, 15.0),
        ("B0RACE0002", "Turbo Drift", "Turbo Drift. Car drift racing.", 3.5, 5, 12.0),
    ]
    df_cat = pd.DataFrame(
        [
            {
                "parent_asin": asin,
                "titulo": titulo,
                "texto": texto,
                "imagem": None,
                "preco": preco,
                "nota_media_treino": nota,
                "n_reviews_treino": n,
            }
            for asin, titulo, texto, nota, n, preco in linhas
        ]
    )
    df_pop = pd.DataFrame(
        [{"parent_asin": a, "n_treino": n, "posicao": i} for i, (a, _, _, _, n, _) in enumerate(linhas, 1)]
    )
    df_cat.to_parquet(pasta / "catalogo.parquet", index=False)
    df_pop.to_parquet(pasta / "popularidade.parquet", index=False)
    return pasta


def _app_detalhes(pasta: Path, *, tfidf: bool = True, bm25: bool = True):
    reg = RegistroBuscadores()
    if tfidf:
        reg.registrar(BuscadorTFIDF(pasta))
    if bm25:
        reg.registrar(BuscadorBM25(pasta))
    return criar_app(dir_artefatos=pasta, registro=reg, carregar_modulos_busca=False)


@pytest.fixture()
def pasta_detalhes(tmp_path: Path) -> Path:
    return _criar_catalogo_detalhes(tmp_path)


def test_detalhes_sem_consulta_mostra_metadados_e_campo_de_consulta(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    with TestClient(app) as client:
        resp = client.get("/jogo/B0FARM0001")

    assert resp.status_code == 200
    html = resp.text
    assert "Farm Simulator" in html
    assert "US$ 29.90" in html
    assert "4.5" in html and "120" in html
    assert "B0FARM0001" in html
    assert TEXTO_FARM in html  # texto completo do catálogo
    assert 'name="q"' in html and "Explicar" in html
    assert "explicacao-tabela" not in html  # sem consulta, sem explicação
    assert "amazon" not in html.lower().replace("amazontins", "")


def test_detalhes_com_consulta_mostra_os_dois_metodos(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    with TestClient(app) as client:
        resp = client.get("/jogo/B0FARM0001?q=farm&metodo=bm25")

    assert resp.status_code == 200
    html = resp.text
    assert 'id="explicacao-tfidf"' in html and 'id="explicacao-bm25"' in html
    assert html.count("<code>farm</code>") >= 2  # uma linha da tabela em cada método
    assert "Score total" in html
    assert "#1" in html  # o jogo de fazenda é o 1º nos dois métodos
    assert "não se comparam" in html and "diretamente" in html
    # "farm" destaca as 3 ocorrências de "farm"; "Farming" fica de fora
    assert len(re.findall(r'<mark class="destaque"[^>]*>[Ff]arm</mark>', html)) == 6
    assert not re.search(r"<mark[^>]*>Farming", html)
    # parâmetros lidos do motor carregado
    assert "k1 = 4.0" in html and "ngram_range = (1, 2)" in html
    assert "não explica o ranking" not in html  # veio de um método léxico


def test_detalhes_posicao_fora_do_top_100_e_termos_sem_contribuicao(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    with TestClient(app) as client:
        resp = client.get("/jogo/B0RACE0001?q=farm of zzzdesconhecido")

    html = resp.text
    assert resp.status_code == 200
    assert html.count("fora do top 100") == 2
    assert "Termos da consulta sem contribuição" in html
    assert "stopword" in html and "fora do vocabulário" in html
    assert "ausente neste jogo" in html


def test_detalhes_origem_neural_avisa_que_nao_explica_o_ranking(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    with TestClient(app) as client:
        resp_neural = client.get("/jogo/B0FARM0001?q=farm&metodo=neural")
        resp_pop = client.get("/jogo/B0FARM0001?q=farm&metodo=popularidade")

    for resp in (resp_neural, resp_pop):
        assert resp.status_code == 200
        assert "não explica o ranking desse método" in resp.text
        assert 'id="explicacao-tfidf"' in resp.text  # a explicação léxica continua


def test_detalhes_asin_inexistente_devolve_404(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    with TestClient(app) as client:
        resp = client.get("/jogo/B0NAOEXISTE?q=farm")
    assert resp.status_code == 404
    assert "Jogo não encontrado" in resp.text


def test_detalhes_motor_ausente_nao_derruba_a_pagina(pasta_detalhes: Path) -> None:
    app_sem_bm25 = _app_detalhes(pasta_detalhes, bm25=False)
    app_sem_nenhum = _app_detalhes(pasta_detalhes, tfidf=False, bm25=False)  # cai no motor falso
    with TestClient(app_sem_bm25) as client:
        resp = client.get("/jogo/B0FARM0001?q=farm")
    assert resp.status_code == 200
    assert "Motor indisponível nesta instância" in resp.text
    assert 'id="explicacao-tfidf"' in resp.text and "<code>farm</code>" in resp.text

    with TestClient(app_sem_nenhum) as client:
        resp = client.get("/jogo/B0FARM0001?q=farm")
    assert resp.status_code == 200
    assert resp.text.count("Sem explicação") == 2


def test_detalhes_escapa_consulta_e_texto_do_catalogo(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    consulta = "<script>alert('xss')</script> farm"
    with TestClient(app) as client:
        resp_q = client.get("/jogo/B0FARM0001", params={"q": consulta, "metodo": "bm25"})
        resp_txt = client.get("/jogo/B0FARM0002?q=farm")
        resp_sem_q = client.get("/jogo/B0FARM0002")
        resp_busca = client.get("/buscar", params={"q": consulta, "metodo": "bm25"})

    assert resp_q.status_code == 200
    assert "<script>alert" not in resp_q.text
    assert "&lt;script&gt;alert" in resp_q.text
    # nenhum <script> além dos do próprio template (htmx)
    assert len(re.findall(r"<script\b", resp_q.text)) == 1
    assert "<script>alert" not in resp_busca.text

    for resp in (resp_txt, resp_sem_q):
        assert resp.status_code == 200
        assert "<img src=x" not in resp.text
        assert "&lt;img src=x onerror=alert(1)&gt;" in resp.text


def test_detalhes_consulta_longa_nao_quebra_link_nem_pagina(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    longa = ("farm " * 400)[:2000]
    emojis = "🎮" * 2000
    with TestClient(app) as client:
        resp = client.get("/jogo/B0FARM0001", params={"q": longa, "metodo": "bm25"})
        resp_emoji = client.get("/jogo/B0FARM0001", params={"q": emojis})
        resp_acima = client.get("/jogo/B0FARM0001", params={"q": "x" * 2001})
        busca = client.get("/buscar", params={"q": emojis, "metodo": "tfidf"})
        busca_longa = client.get("/buscar", params={"q": longa, "metodo": "bm25"})

    assert resp.status_code == 200 and "consulta-exibida" in resp.text
    assert resp_emoji.status_code == 200
    assert resp_acima.status_code == 422  # a regra de 2000 caracteres é da rota
    assert busca.status_code == 200 and busca_longa.status_code == 200

    # O link do card cabe no limite e abre a página de detalhes
    links = re.findall(r'href="(/jogo/[^"]+)"', busca_longa.text)
    assert links
    with TestClient(app) as client:
        for link in links:
            assert len(link) < 7000
            assert client.get(link.replace("&amp;", "&")).status_code == 200
    for link in re.findall(r'href="(/jogo/[^"]+)"', busca.text):
        assert len(link) < 7000


def test_link_jogo_codifica_e_limita_consulta() -> None:
    assert link_jogo("B0FARM0001") == "/jogo/B0FARM0001"
    assert link_jogo("B0FARM0001", "") == "/jogo/B0FARM0001"
    assert link_jogo("B0FARM0001", "open world & rpg", "bm25") == (
        "/jogo/B0FARM0001?q=open+world+%26+rpg&metodo=bm25"
    )
    assert len(link_jogo("B0FARM0001", "🎮" * 2000, "bm25")) < 7000


def test_cards_da_busca_e_da_loja_levam_para_detalhes(pasta_detalhes: Path) -> None:
    app = _app_detalhes(pasta_detalhes)
    with TestClient(app) as client:
        busca = client.get("/buscar?q=farm&metodo=tfidf")
        loja = client.get("/")

    assert "Ver detalhes" in busca.text and "Ver produto" not in busca.text
    # título e botão apontam para a mesma página, levando consulta e método
    assert busca.text.count('href="/jogo/B0FARM0001?q=farm&amp;metodo=tfidf"') == 2
    assert 'href="/jogo/B0FARM0001"' in loja.text
    assert "amazon.com" not in busca.text and "amazon.com" not in loja.text


def test_destaque_unigrama_e_bigrama_sobrepostos_sem_html_quebrado() -> None:
    texto = "World of <Warcraft> & more"
    trechos = [
        {"inicio": 0, "fim": 5, "termo": "world", "tipo": "unigrama", "contribuicao": 0.2},
        {"inicio": 9, "fim": 19, "termo": "warcraft", "tipo": "unigrama", "contribuicao": 0.4},
        {"inicio": 0, "fim": 19, "termo": "world warcraft", "tipo": "bigrama", "contribuicao": 0.8},
    ]
    html = str(renderizar_destaque(texto, trechos))
    assert html.count("<mark") == html.count("</mark>") > 0
    # sem <mark> aninhado: entre cada abertura e fechamento não há outra abertura
    assert not re.search(r"<mark[^>]*>[^<]*<mark", html)
    assert "&lt;Warcraft&gt;" in html and "&amp; more" in html
    assert "<Warcraft>" not in html
    # remove as marcações e sobra exatamente o texto escapado
    sem_marcas = re.sub(r"</?mark[^>]*>", "", html)
    assert sem_marcas == "World of &lt;Warcraft&gt; &amp; more"
    assert "destaque-bigrama" in html


def test_destaque_intensidade_proporcional_a_contribuicao() -> None:
    texto = "alfa beta"
    trechos = [
        {"inicio": 0, "fim": 4, "termo": "alfa", "tipo": "unigrama", "contribuicao": 0.8},
        {"inicio": 5, "fim": 9, "termo": "beta", "tipo": "unigrama", "contribuicao": 0.2},
    ]
    html = str(renderizar_destaque(texto, trechos))
    intensidades = [float(v) for v in re.findall(r"--int:([0-9.]+)", html)]
    assert intensidades == [1.0, 0.25]


def test_destaque_sem_trechos_apenas_escapa() -> None:
    assert str(renderizar_destaque("a < b", [])) == "a &lt; b"


# ---------------------------------------------------------------------------
# T16 — aba "Comparar texto" na página do jogo
# ---------------------------------------------------------------------------

def _criar_segmentos_teste(pasta: Path) -> Path:
    """Cria ``com_reviews_uteis/segmentos.parquet`` sintético para testes web."""
    subdir = pasta / "com_reviews_uteis"
    subdir.mkdir(parents=True, exist_ok=True)
    df_seg = pd.DataFrame(
        [
            {
                "parent_asin": "B0FARM0001",
                "ordem": 1,
                "parte": "titulo",
                "texto": "Farm Simulator",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
            {
                "parent_asin": "B0FARM0001",
                "ordem": 2,
                "parte": "features",
                "texto": "Grow crops and raise animals.",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
            {
                "parent_asin": "B0FARM0001",
                "ordem": 3,
                "parte": "descricao",
                "texto": "Relaxing farm management game.",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
            {
                "parent_asin": "B0FARM0001",
                "ordem": 4,
                "parte": "review",
                "texto": 'Best farm game <script>alert("xss")</script> & <img src=x onerror=alert(1)> ever.',
                "nota": 5,
                "helpful_vote": 14,
                "timestamp": 1609459200000,  # 01/01/2021 UTC
                "cortada": True,
            },
            # Jogo sem features e sem reviews elegíveis
            {
                "parent_asin": "B0RACE0001",
                "ordem": 1,
                "parte": "titulo",
                "texto": "Turbo Racing",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
            {
                "parent_asin": "B0RACE0001",
                "ordem": 2,
                "parte": "descricao",
                "texto": "Car racing circuit.",
                "nota": pd.NA,
                "helpful_vote": pd.NA,
                "timestamp": pd.NA,
                "cortada": pd.NA,
            },
        ]
    )
    df_seg["nota"] = df_seg["nota"].astype("Int64")
    df_seg["helpful_vote"] = df_seg["helpful_vote"].astype("Int64")
    df_seg["timestamp"] = df_seg["timestamp"].astype("Int64")
    df_seg["cortada"] = df_seg["cortada"].astype("boolean")
    df_seg.to_parquet(subdir / "segmentos.parquet", index=False)
    return subdir / "segmentos.parquet"


def test_comparar_texto_sem_e_com_consulta_preserva_busca_e_escapa_html(pasta_detalhes: Path) -> None:
    _criar_segmentos_teste(pasta_detalhes)
    app = _app_detalhes(pasta_detalhes)

    with TestClient(app) as client:
        # Aba padrão (Detalhes) com consulta mantém a explicação e exibe link para Comparar texto preservando q/metodo
        resp_det = client.get("/jogo/B0FARM0001?q=farm&metodo=bm25")
        assert resp_det.status_code == 200
        assert 'id="explicacao-bm25"' in resp_det.text
        assert "Comparar texto" in resp_det.text
        assert 'href="/jogo/B0FARM0001?aba=comparar&amp;q=farm&amp;metodo=bm25"' in resp_det.text

        # Alterna para Comparar texto preservando a busca no link de volta para Detalhes
        resp_cmp = client.get("/jogo/B0FARM0001?aba=comparar&q=farm&metodo=bm25")
        assert resp_cmp.status_code == 200
        html = resp_cmp.text
        assert 'href="/jogo/B0FARM0001?q=farm&amp;metodo=bm25"' in html
        assert 'aria-current="page">Comparar texto</a>' in html
        assert "Sem reviews" in html and "Com reviews" in html
        assert "A busca usa a versão <strong>sem reviews</strong> por padrão" in html
        assert "Título" in html and "Features" in html and "Descrição" in html
        assert "Review #1" in html
        assert "14 votos" in html
        assert "01/01/2021" in html
        assert "cortada em 500 car." in html
        # Escape de HTML vindo de review de usuário
        assert '<script>alert("xss")</script>' not in html
        assert "<img src=x onerror=alert(1)>" not in html
        assert "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;" in html
        assert "&lt;img src=x onerror=alert(1)&gt;" in html
        # Nenhum <script> extra além de htmx
        assert len(re.findall(r"<script\b", html)) == 1

        # Também funciona sem consulta q
        resp_sem_q = client.get("/jogo/B0FARM0001?aba=comparar")
        assert resp_sem_q.status_code == 200
        assert 'href="/jogo/B0FARM0001"' in resp_sem_q.text
        assert "1 review" in resp_sem_q.text


def test_comparar_texto_jogo_sem_reviews_e_sem_features(pasta_detalhes: Path) -> None:
    _criar_segmentos_teste(pasta_detalhes)
    app = _app_detalhes(pasta_detalhes)

    with TestClient(app) as client:
        resp = client.get("/jogo/B0RACE0001?aba=comparar")

    assert resp.status_code == 200
    html = resp.text
    assert "Nenhuma review elegível do treino" in html
    assert "0 reviews" in html
    # Jogo sem features não gera bloco vazio de features (apenas legenda mantém a palavra Features)
    assert 'class="seg-bloco parte-features"' not in html
    assert 'class="seg-bloco parte-titulo"' in html
    assert 'class="seg-bloco parte-descricao"' in html


def test_comparar_texto_sem_arquivo_de_segmentos_mantem_loja_funcionando(pasta_detalhes: Path) -> None:
    assert not (pasta_detalhes / "com_reviews_uteis" / "segmentos.parquet").exists()
    app = _app_detalhes(pasta_detalhes)

    with TestClient(app) as client:
        resp_det = client.get("/jogo/B0FARM0001?q=farm&metodo=bm25")
        resp_cmp = client.get("/jogo/B0FARM0001?aba=comparar")

    assert resp_det.status_code == 200
    assert "Comparar texto" not in resp_det.text
    assert 'id="explicacao-bm25"' in resp_det.text

    assert resp_cmp.status_code == 200
    assert "Comparação indisponível nesta instância" in resp_cmp.text
    assert "Voltar aos detalhes do jogo" in resp_cmp.text
