"""Testes da página ``/metricas`` (T08 parte 1) com dados sintéticos."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.contratos import RegistroBuscadores
from src.web.main import criar_app


def _criar_catalogo_minimo(pasta: Path) -> None:
    """Cria catálogo e popularidade mínimos para subir o app em testes sintéticos."""
    pasta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "parent_asin": "B0METR0001",
                "titulo": "Chronicle Quest",
                "texto": "Chronicle Quest RPG adventure.",
                "imagem": None,
                "preco": 39.9,
                "nota_media_treino": 4.6,
                "n_reviews_treino": 15,
            }
        ]
    ).to_parquet(pasta / "catalogo.parquet", index=False)
    pd.DataFrame(
        [{"parent_asin": "B0METR0001", "n_treino": 15, "posicao": 1}]
    ).to_parquet(pasta / "popularidade.parquet", index=False)


def _linha_comp(
    metodo: str,
    segmento: str,
    metrica: str,
    k: int,
    n_consultas: int,
    sem: float,
    com: float,
    *,
    ic_meia: float = 0.01,
    dif_ic_inf: float | None = None,
    dif_ic_sup: float | None = None,
) -> dict:
    dif = round(com - sem, 6)
    var_rel = (dif / sem * 100.0) if sem > 0 else 0.0
    if dif_ic_inf is None:
        dif_ic_inf = round(dif - 0.005, 6)
    if dif_ic_sup is None:
        dif_ic_sup = round(dif + 0.005, 6)
    return {
        "metodo": metodo,
        "segmento": segmento,
        "metrica": metrica,
        "k": k,
        "n_consultas": n_consultas,
        "sem_reviews": sem,
        "sem_ic_inf": round(max(0.0, sem - ic_meia), 6),
        "sem_ic_sup": round(min(1.0, sem + ic_meia), 6),
        "com_reviews": com,
        "com_ic_inf": round(max(0.0, com - ic_meia), 6),
        "com_ic_sup": round(min(1.0, com + ic_meia), 6),
        "diferenca": dif,
        "dif_ic_inf": dif_ic_inf,
        "dif_ic_sup": dif_ic_sup,
        "variacao_relativa_pct": var_rel,
    }


def _linha_base(
    metodo: str,
    split: str,
    segmento: str,
    metrica: str,
    k: int,
    valor: float,
    n_consultas: int,
    ic_meia: float | None = 0.005,
) -> dict:
    return {
        "metodo": metodo,
        "split": split,
        "segmento": segmento,
        "metrica": metrica,
        "k": k,
        "valor": valor,
        "n_consultas": n_consultas,
        "ic_inf": round(max(0.0, valor - ic_meia), 6) if ic_meia is not None else float("nan"),
        "ic_sup": round(valor + ic_meia, 6) if ic_meia is not None else float("nan"),
    }


def _criar_artefatos_completos(
    pasta: Path,
    *,
    incluir_bge: bool = False,
    incluir_bge_reviews: bool = False,
    incluir_test_split: bool = False,
    direcao_geral: str = "misto_real",
) -> Path:
    """Popula ``metricas.parquet``, ``comparacao.parquet`` e ``resumo.json`` sintéticos."""
    _criar_catalogo_minimo(pasta)
    dir_rev = pasta / "com_reviews_uteis"
    dir_rev.mkdir(parents=True, exist_ok=True)

    contagens = {
        "todos": 1200,
        "item_conhecido": 800,
        "item_novo": 400,
        "com_titulo": 100,
        "sem_titulo": 1100,
    }

    # Valores sintéticos controlados por cenário para testar a derivação da resposta
    if direcao_geral == "queda":
        pares_seg = {
            "todos": (0.40, 0.30, 0.15, 0.10),
            "item_conhecido": (0.38, 0.28, 0.14, 0.09),
            "item_novo": (0.42, 0.32, 0.16, 0.11),
            "com_titulo": (0.70, 0.65, 0.40, 0.35),
            "sem_titulo": (0.37, 0.27, 0.12, 0.08),
        }
    elif direcao_geral == "tudo_ganha":
        pares_seg = {
            "todos": (0.30, 0.42, 0.10, 0.16),
            "item_conhecido": (0.28, 0.44, 0.09, 0.17),
            "item_novo": (0.32, 0.38, 0.11, 0.14),
            "com_titulo": (0.70, 0.80, 0.40, 0.50),
            "sem_titulo": (0.27, 0.39, 0.08, 0.14),
        }
    else:
        # Padrão realista: geral ganha, conhecidos ganham, novos caem
        pares_seg = {
            "todos": (0.35, 0.45, 0.12, 0.17),
            "item_conhecido": (0.32, 0.48, 0.11, 0.19),
            "item_novo": (0.41, 0.38, 0.14, 0.12),
            "com_titulo": (0.80, 0.86, 0.40, 0.47),
            "sem_titulo": (0.31, 0.41, 0.10, 0.15),
        }

    linhas_comp: list[dict] = []
    linhas_base: list[dict] = []

    for seg, n_c in contagens.items():
        r100_s, r100_c, ndcg_s, ndcg_c = pares_seg[seg]
        for idx_m, metodo in enumerate(("bm25", "tfidf")):
            ajuste = -0.02 * idx_m
            r10_s, r10_c = round(r100_s * 0.5 + ajuste, 4), round(r100_c * 0.5 + ajuste, 4)
            mrr_s, mrr_c = round(ndcg_s * 0.8 + ajuste * 0.5, 4), round(ndcg_c * 0.8 + ajuste * 0.5, 4)

            # Em com_titulo no TF-IDF MRR@10 colocamos IC incluindo zero para testar o aviso
            mrr_ic_inf = -0.004 if (seg == "com_titulo" and metodo == "tfidf") else None
            mrr_ic_sup = 0.012 if (seg == "com_titulo" and metodo == "tfidf") else None

            linhas_comp.extend(
                [
                    _linha_comp(metodo, seg, "recall", 10, n_c, r10_s, r10_c),
                    _linha_comp(metodo, seg, "recall", 100, n_c, round(r100_s + ajuste, 4), round(r100_c + ajuste, 4)),
                    _linha_comp(metodo, seg, "ndcg", 10, n_c, round(ndcg_s + ajuste * 0.5, 4), round(ndcg_c + ajuste * 0.5, 4)),
                    _linha_comp(
                        metodo,
                        seg,
                        "mrr",
                        10,
                        n_c,
                        mrr_s,
                        mrr_c,
                        dif_ic_inf=mrr_ic_inf,
                        dif_ic_sup=mrr_ic_sup,
                    ),
                ]
            )
            linhas_base.extend(
                [
                    _linha_base(metodo, "val", seg, "recall", 10, r10_s, n_c),
                    _linha_base(metodo, "val", seg, "recall", 100, round(r100_s + ajuste, 4), n_c),
                    _linha_base(metodo, "val", seg, "ndcg", 10, round(ndcg_s + ajuste * 0.5, 4), n_c),
                    _linha_base(metodo, "val", seg, "mrr", 10, mrr_s, n_c),
                ]
            )

        # Popularidade na validação (0 em item_novo)
        pop_r100 = 0.0 if seg == "item_novo" else 0.0600
        pop_ndcg = 0.0 if seg == "item_novo" else 0.0055
        linhas_base.extend(
            [
                _linha_base("popularidade", "val", seg, "recall", 10, pop_r100 * 0.2, n_c),
                _linha_base("popularidade", "val", seg, "recall", 100, pop_r100, n_c),
                _linha_base("popularidade", "val", seg, "ndcg", 10, pop_ndcg, n_c),
                _linha_base("popularidade", "val", seg, "mrr", 10, pop_ndcg * 0.6, n_c),
            ]
        )

        if incluir_bge:
            linhas_base.extend(
                [
                    _linha_base("bge", "val", seg, "recall", 10, 0.2800, n_c),
                    _linha_base("bge", "val", seg, "recall", 100, 0.5100, n_c),
                    _linha_base("bge", "val", seg, "ndcg", 10, 0.1900, n_c),
                    _linha_base("bge", "val", seg, "mrr", 10, 0.1500, n_c),
                ]
            )
        if incluir_bge_reviews:
            linhas_base.extend(
                [
                    _linha_base("bge_reviews", "val", seg, "recall", 10, 0.3200, n_c),
                    _linha_base("bge_reviews", "val", seg, "recall", 100, 0.5600, n_c),
                    _linha_base("bge_reviews", "val", seg, "ndcg", 10, 0.2200, n_c),
                    _linha_base("bge_reviews", "val", seg, "mrr", 10, 0.1800, n_c),
                ]
            )

    # Qualidade da lista para popularidade (e BGE se presente) em metricas.parquet
    linhas_base.extend(
        [
            _linha_base("popularidade", "val", "todos", "cobertura", 10, 0.0002, 1200, ic_meia=None),
            _linha_base("popularidade", "val", "todos", "cobertura", 100, 0.0021, 1200, ic_meia=None),
            _linha_base("popularidade", "val", "todos", "novidade", 10, 7.94, 1200),
            _linha_base("popularidade", "val", "todos", "novidade", 100, 9.34, 1200),
            _linha_base("popularidade", "val", "todos", "diversidade", 10, 0.9633, 1200),
            _linha_base("popularidade", "val", "todos", "diversidade", 100, 0.9678, 1200),
        ]
    )

    if incluir_test_split:
        # Valores sentinela no split "test" que NUNCA podem aparecer na tela
        for met, k, val in (("recall", 10, 0.9876), ("recall", 100, 0.9876), ("ndcg", 10, 0.9765), ("mrr", 10, 0.9654)):
            linhas_base.append(_linha_base("bm25", "test", "todos", met, k, val, 77777))
            linhas_base.append(_linha_base("bge", "test", "todos", met, k, val, 77777))
            linhas_base.append(_linha_base("bge_reviews", "test", "todos", met, k, val, 77777))

    pd.DataFrame(linhas_comp).to_parquet(dir_rev / "comparacao.parquet", index=False)
    pd.DataFrame(linhas_base).to_parquet(pasta / "metricas.parquet", index=False)

    resumo = {
        "split": "val",
        "n_bootstrap": 1000,
        "procedimento_latencia": "Amostra sintética de 100 consultas, uma por vez.",
        "geracao": {
            "parametros": {"max_reviews": 10, "max_chars": 500, "tamanho_min_review": 100},
            "jogos": {
                "total_jogos": 500,
                "jogos_com_reviews": 380,
                "jogos_sem_reviews": 120,
                "pct_jogos_com_reviews": 76.0,
            },
        },
        "metricas_lista": [
            {"metodo": "bm25", "segmento": "todos", "metrica": "cobertura", "k": 10, "sem_reviews": 0.5500, "com_reviews": 0.6600, "diferenca": 0.1100},
            {"metodo": "bm25", "segmento": "todos", "metrica": "cobertura", "k": 100, "sem_reviews": 0.9400, "com_reviews": 0.9700, "diferenca": 0.0300},
            {"metodo": "bm25", "segmento": "todos", "metrica": "novidade", "k": 10, "sem_reviews": 17.50, "com_reviews": 16.60, "diferenca": -0.90},
            {"metodo": "bm25", "segmento": "todos", "metrica": "novidade", "k": 100, "sem_reviews": 17.40, "com_reviews": 16.70, "diferenca": -0.70},
            {"metodo": "bm25", "segmento": "todos", "metrica": "diversidade", "k": 10, "sem_reviews": 0.7700, "com_reviews": 0.8100, "diferenca": 0.0400},
            {"metodo": "bm25", "segmento": "todos", "metrica": "diversidade", "k": 100, "sem_reviews": 0.9000, "com_reviews": 0.9200, "diferenca": 0.0200},
            {"metodo": "tfidf", "segmento": "todos", "metrica": "cobertura", "k": 10, "sem_reviews": 0.5200, "com_reviews": 0.6000, "diferenca": 0.0800},
            {"metodo": "tfidf", "segmento": "todos", "metrica": "novidade", "k": 10, "sem_reviews": 17.80, "com_reviews": 17.20, "diferenca": -0.60},
            {"metodo": "tfidf", "segmento": "todos", "metrica": "diversidade", "k": 10, "sem_reviews": 0.7300, "com_reviews": 0.7800, "diferenca": 0.0500},
        ],
        "desempenho": {
            "bm25": {
                "sem_reviews": {
                    "tempo_construcao_s": 6.20,
                    "amostra_unitaria": {"n_consultas": 100, "latencia_media_ms": 1.20, "latencia_p50_ms": 0.95, "latencia_p95_ms": 2.60},
                },
                "com_reviews": {
                    "tempo_construcao_s": 12.40,
                    "amostra_unitaria": {"n_consultas": 100, "latencia_media_ms": 2.00, "latencia_p50_ms": 1.50, "latencia_p95_ms": 4.60},
                },
            },
            "tfidf": {
                "sem_reviews": {
                    "tempo_construcao_s": 18.50,
                    "amostra_unitaria": {"n_consultas": 100, "latencia_media_ms": 1.40, "latencia_p50_ms": 1.25, "latencia_p95_ms": 2.20},
                },
                "com_reviews": {
                    "tempo_construcao_s": 37.00,
                    "amostra_unitaria": {"n_consultas": 100, "latencia_media_ms": 1.68, "latencia_p50_ms": 1.50, "latencia_p95_ms": 2.64},
                },
            },
        },
    }
    (dir_rev / "resumo.json").write_text(json.dumps(resumo), encoding="utf-8")
    return pasta


def _app_metricas(pasta: Path):
    return criar_app(
        dir_artefatos=pasta,
        registro=RegistroBuscadores(),
        carregar_modulos_busca=False,
    )


def test_pagina_metricas_completa_com_bge_ausente_e_filtros(tmp_path: Path) -> None:
    pasta = _criar_artefatos_completos(tmp_path)
    app = _app_metricas(pasta)

    with TestClient(app) as client:
        # Link no cabeçalho aparece a partir da loja inicial
        resp_home = client.get("/")
        assert resp_home.status_code == 200
        assert 'href="/metricas"' in resp_home.text
        assert "Métricas" in resp_home.text

        # Página /metricas completa
        resp = client.get("/metricas")
        assert resp.status_code == 200
        html = resp.text

        assert "Acrescentar reviews ao texto do jogo melhora a busca?" in html
        assert "Somente validação" in html
        assert "Sim, no geral — com forte ganho em jogos conhecidos, mas queda nos jogos novos." in html
        assert "Recall@K = HitRate@K" in html
        assert "1.200" in html  # formato pt-BR com ponto de milhar
        assert "0,4500" in html and "+0,1000" in html  # formato pt-BR com vírgula e sinal
        assert "Ganho" in html
        assert "Aguardando resultados" in html  # BGE-M3 ausente
        assert "Popularidade" in html
        assert "Pop. 0,060" in html
        assert 'role="img"' in html and "<svg" in html
        assert ">0,00<" in html  # eixo começando em zero
        # Qualidade da lista e desempenho
        assert "Cobertura@10" in html and "Novidade@10" in html and "Diversidade@10" in html
        assert "12,40 s" in html and "4,60 ms" in html
        # Sem marca da Amazon (exceto Amazontins) e sem <script> extra além do htmx
        assert "amazon" not in html.lower().replace("amazontins", "")
        assert len(re.findall(r"<script\b", html)) == 1

        # Segmento jogos novos mostra queda com sinal e rótulo
        resp_novos = client.get("/metricas?segmento=item_novo")
        assert resp_novos.status_code == 200
        assert "Jogos novos" in resp_novos.text
        assert "400" in resp_novos.text
        assert "Queda" in resp_novos.text
        assert "−0,0300" in resp_novos.text

        # Segmento com_titulo mostra indicação de IC incluindo zero no MRR@10 do TF-IDF
        resp_tit = client.get("/metricas?segmento=com_titulo")
        assert resp_tit.status_code == 200
        assert "IC inclui zero" in resp_tit.text
        assert "inclui 0" in resp_tit.text

        # Requisição HTMX retorna só o bloco parcial do segmento
        resp_hx = client.get("/metricas?segmento=item_conhecido", headers={"HX-Request": "true"})
        assert resp_hx.status_code == 200
        assert "<!DOCTYPE html>" not in resp_hx.text
        assert 'id="metricas-segmento-bloco"' in resp_hx.text
        assert "Jogos conhecidos" in resp_hx.text

        # Segmento inválido cai com segurança para "todos"
        resp_inv = client.get("/metricas?segmento=inexistente")
        assert resp_inv.status_code == 200
        assert "1.200" in resp_inv.text


def test_resposta_curta_acompanha_mudanca_nos_dados(tmp_path: Path) -> None:
    pasta_queda = _criar_artefatos_completos(tmp_path / "queda", direcao_geral="queda")
    pasta_ganho = _criar_artefatos_completos(tmp_path / "ganho", direcao_geral="tudo_ganha")

    with TestClient(_app_metricas(pasta_queda)) as client:
        html_queda = client.get("/metricas").text
    assert "Não — acrescentar reviews reduz o desempenho geral" in html_queda
    assert "Sim, no geral" not in html_queda

    with TestClient(_app_metricas(pasta_ganho)) as client:
        html_ganho = client.get("/metricas").text
    assert "Sim — melhora o resultado geral, tanto em jogos conhecidos quanto em jogos novos." in html_ganho


def test_bge_presente_em_metricas_parquet_entra_sem_inventar_ic_pareado(tmp_path: Path) -> None:
    pasta = _criar_artefatos_completos(tmp_path, incluir_bge=True, incluir_bge_reviews=True)
    app = _app_metricas(pasta)

    with TestClient(app) as client:
        html = client.get("/metricas").text

    assert "BGE-M3" in html
    assert "Aguardando resultados" not in html
    assert "0,5100" in html  # bge sem reviews Recall@100
    assert "0,5600" in html  # bge_reviews com reviews Recall@100
    assert "+0,0500" in html
    # Diferença vinda só de metricas.parquet NÃO inventa IC pareado
    assert "sem IC pareado" in html


def test_bge_somente_sem_reviews_mostra_com_indisponivel(tmp_path: Path) -> None:
    pasta = _criar_artefatos_completos(tmp_path, incluir_bge=True, incluir_bge_reviews=False)
    app = _app_metricas(pasta)

    with TestClient(app) as client:
        html = client.get("/metricas").text

    assert "0,5100" in html
    assert "indisponível" in html
    assert "Aguardando resultados" not in html


def test_linhas_de_split_test_sao_ignoradas(tmp_path: Path) -> None:
    pasta = _criar_artefatos_completos(
        tmp_path, incluir_bge=False, incluir_bge_reviews=False, incluir_test_split=True
    )
    app = _app_metricas(pasta)

    with TestClient(app) as client:
        html = client.get("/metricas").text

    # Nenhum valor sentinela do split "test" aparece na página
    assert "0,9876" not in html
    assert "0,9765" not in html
    assert "77.777" not in html
    # BGE só existia no split "test", então continua aguardando resultados na validação
    assert "Aguardando resultados" in html


def test_somente_linhas_de_teste_resulta_em_estado_vazio_de_validacao(tmp_path: Path) -> None:
    _criar_catalogo_minimo(tmp_path)
    df_so_teste = pd.DataFrame(
        [_linha_base("bm25", "test", "todos", "recall", 100, 0.9999, 55555)]
    )
    df_so_teste.to_parquet(tmp_path / "metricas.parquet", index=False)

    with TestClient(_app_metricas(tmp_path)) as client:
        resp = client.get("/metricas")

    assert resp.status_code == 200
    assert "Nenhum arquivo de métricas de validação encontrado" in resp.text
    assert "0,9999" not in resp.text
    assert "55.555" not in resp.text


def test_sem_arquivos_com_reviews_mostra_base_e_avisa(tmp_path: Path) -> None:
    _criar_catalogo_minimo(tmp_path)
    df_base = pd.DataFrame(
        [
            _linha_base("bm25", "val", "todos", "recall", 10, 0.2100, 900),
            _linha_base("bm25", "val", "todos", "recall", 100, 0.3800, 900),
            _linha_base("bm25", "val", "todos", "ndcg", 10, 0.1300, 900),
            _linha_base("bm25", "val", "todos", "mrr", 10, 0.1050, 900),
            _linha_base("popularidade", "val", "todos", "recall", 100, 0.0600, 900),
            _linha_base("popularidade", "val", "todos", "ndcg", 10, 0.0050, 900),
        ]
    )
    df_base.to_parquet(tmp_path / "metricas.parquet", index=False)

    with TestClient(_app_metricas(tmp_path)) as client:
        resp = client.get("/metricas")

    assert resp.status_code == 200
    html = resp.text
    assert "Comparação com reviews indisponível nesta instância" in html
    assert "0,3800" in html
    assert "0,1300" in html
    # Sem comparação com reviews, a resposta curta derivada desaparece
    assert 'class="veredito-manchete"' not in html
    # Sem resumo.json, seção de tempos avisa indisponibilidade sem quebrar
    assert "Medições de tempo indisponíveis nesta instância" in html


def test_sem_nenhum_arquivo_de_metricas_nao_quebra_nem_escreve_em_disco(tmp_path: Path) -> None:
    _criar_catalogo_minimo(tmp_path)
    arquivos_antes = sorted(p.name for p in tmp_path.iterdir())

    with TestClient(_app_metricas(tmp_path)) as client:
        resp = client.get("/metricas")

    assert resp.status_code == 200
    html = resp.text
    assert "Acrescentar reviews ao texto do jogo melhora a busca?" in html
    assert "Nenhum arquivo de métricas de validação encontrado" in html
    assert "Recall@K = HitRate@K" in html
    assert sorted(p.name for p in tmp_path.iterdir()) == arquivos_antes
