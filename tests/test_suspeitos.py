"""Testes da marcação de itens suspeitos (T13) com dados sintéticos em pasta temporária."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.dados.suspeitos import (
    ARQUIVO_MANUAIS_PADRAO,
    CATEGORIAS_SUSPEITAS,
    carregar_suspeitos_manuais,
    contar_suspeitos_validacao,
    gerar_itens_suspeitos,
    validar_suspeitos,
)


def _criar_base_sintetica(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Cria raw/, artefatos/ e CSV manual sintéticos isolados em ``tmp_path``."""
    dir_raw = tmp_path / "raw"
    dir_art = tmp_path / "artefatos"
    dir_res = dir_art / "resultados"
    dir_raw.mkdir(parents=True)
    dir_res.mkdir(parents=True)

    meta_linhas = [
        {"parent_asin": "ITEM_VG", "main_category": "Video Games"},
        {"parent_asin": "ITEM_NULA", "main_category": None},
        {"parent_asin": "ITEM_VAZIA", "main_category": "   "},
        {"parent_asin": "ITEM_SW", "main_category": "Software"},
        {"parent_asin": "ITEM_TOYS", "main_category": "Toys & Games"},
        {"parent_asin": "ITEM_SPORTS", "main_category": "Sports & Outdoors"},
        {"parent_asin": "ITEM_BOOK", "main_category": "Books"},
        {"parent_asin": "ITEM_KINDLE", "main_category": "Buy a Kindle"},
        {"parent_asin": "ITEM_GROCERY", "main_category": "Grocery"},
        {"parent_asin": "ITEM_MANUAL_VG", "main_category": "Video Games"},
        {"parent_asin": "ITEM_SOBREPOSTO", "main_category": "All Beauty"},
        {"parent_asin": "ITEM_FORA_CAT", "main_category": "Books"},
    ]
    with (dir_raw / "meta_Video_Games.jsonl").open("w", encoding="utf-8") as f:
        for obj in meta_linhas:
            f.write(json.dumps(obj) + "\n")

    asins_cat = [m["parent_asin"] for m in meta_linhas if m["parent_asin"] != "ITEM_FORA_CAT"]
    df_cat = pd.DataFrame(
        {
            "parent_asin": pd.Series(asins_cat, dtype="string"),
            "titulo": pd.Series([f"Titulo {a}" for a in asins_cat], dtype="string"),
            "texto": pd.Series([f"Texto {a}" for a in asins_cat], dtype="string"),
            "imagem": pd.Series([None] * len(asins_cat), dtype="string"),
            "preco": pd.Series([19.99] * len(asins_cat), dtype="float64"),
            "nota_media_treino": pd.Series([4.5] * len(asins_cat), dtype="float64"),
            "n_reviews_treino": pd.Series([10] * len(asins_cat), dtype="int64"),
        }
    )
    df_cat.to_parquet(dir_art / "catalogo.parquet", index=False)

    csv_manual = tmp_path / "suspeitos_manuais.csv"
    csv_manual.write_text(
        "parent_asin,motivo\n"
        "ITEM_MANUAL_VG,Cartão de assinatura (não é jogo)\n"
        "ITEM_SOBREPOSTO,Cosmético conferido manualmente\n"
        "ITEM_INEXISTENTE,Não está no catálogo\n",
        encoding="utf-8",
    )
    return dir_raw, dir_art, csv_manual


def test_categorias_suspeitas_nao_incluem_proibidas() -> None:
    proibidas = {"Video Games", "", "Software", "Toys & Games", "Sports & Outdoors"}
    assert CATEGORIAS_SUSPEITAS.isdisjoint(proibidas)
    for esperada in ("Books", "Buy a Kindle", "Grocery", "All Beauty", "Automotive"):
        assert esperada in CATEGORIAS_SUSPEITAS


def test_csv_manual_versionado_eh_valido() -> None:
    df = carregar_suspeitos_manuais(ARQUIVO_MANUAIS_PADRAO)
    assert list(df.columns) == ["parent_asin", "motivo"]
    assert len(df) >= 1
    assert not df["parent_asin"].duplicated().any()
    assert (df["motivo"].str.strip() != "").all()


def test_gerar_itens_suspeitos_regra_manual_e_integridade(tmp_path: Path) -> None:
    dir_raw, dir_art, csv_manual = _criar_base_sintetica(tmp_path)
    cat_bytes_antes = (dir_art / "catalogo.parquet").read_bytes()

    caminho, df, resumo = gerar_itens_suspeitos(
        dir_raw=dir_raw,
        dir_artefatos=dir_art,
        caminho_manuais=csv_manual,
    )

    assert caminho == dir_art / "itens_suspeitos.parquet"
    assert caminho.exists()
    # Não altera o catálogo existente
    assert (dir_art / "catalogo.parquet").read_bytes() == cat_bytes_antes

    validar_suspeitos(df)
    assert list(df.columns) == ["parent_asin", "motivo", "origem"]

    mapa = {
        r.parent_asin: (r.motivo, r.origem)
        for r in df.itertuples(index=False)
    }

    # Marcados pela regra
    assert mapa["ITEM_BOOK"] == ("main_category=Books", "regra")
    assert mapa["ITEM_KINDLE"] == ("main_category=Buy a Kindle", "regra")
    assert mapa["ITEM_GROCERY"] == ("main_category=Grocery", "regra")

    # Marcados manualmente (incluindo sobreposição com precedência manual e sem duplicação)
    assert mapa["ITEM_MANUAL_VG"] == ("Cartão de assinatura (não é jogo)", "manual")
    assert mapa["ITEM_SOBREPOSTO"] == ("Cosmético conferido manualmente", "manual")

    # NÃO marcados: categorias protegidas ou itens fora do catálogo
    for nao_marcado in (
        "ITEM_VG",
        "ITEM_NULA",
        "ITEM_VAZIA",
        "ITEM_SW",
        "ITEM_TOYS",
        "ITEM_SPORTS",
        "ITEM_FORA_CAT",
        "ITEM_INEXISTENTE",
    ):
        assert nao_marcado not in mapa

    assert resumo.total_catalogo == 11
    assert resumo.total_suspeitos == 5
    assert resumo.por_regra == 3
    assert resumo.por_manual == 2
    assert resumo.manuais_fora_catalogo == 1


def test_contar_suspeitos_validacao_sintetica(tmp_path: Path) -> None:
    dir_raw, dir_art, csv_manual = _criar_base_sintetica(tmp_path)
    gerar_itens_suspeitos(
        dir_raw=dir_raw,
        dir_artefatos=dir_art,
        caminho_manuais=csv_manual,
    )

    df_val = pd.DataFrame(
        [
            {"query_id": "val_0", "parent_asin": "ITEM_VG"},
            {"query_id": "val_1", "parent_asin": "ITEM_BOOK"},
        ]
    )
    df_val.to_parquet(dir_art / "consultas_val.parquet", index=False)

    df_pop = pd.DataFrame(
        [
            {"query_id": "val_0", "parent_asin": "ITEM_BOOK", "posicao": 1, "score": 100.0},
            {"query_id": "val_0", "parent_asin": "ITEM_VG", "posicao": 2, "score": 90.0},
            {"query_id": "val_0", "parent_asin": "ITEM_GROCERY", "posicao": 15, "score": 50.0},
            {"query_id": "val_1", "parent_asin": "ITEM_BOOK", "posicao": 1, "score": 100.0},
            {"query_id": "val_1", "parent_asin": "ITEM_VG", "posicao": 2, "score": 90.0},
            {"query_id": "val_1", "parent_asin": "ITEM_GROCERY", "posicao": 15, "score": 50.0},
        ]
    )
    df_pop.to_parquet(dir_art / "resultados" / "popularidade_val.parquet", index=False)

    rel = contar_suspeitos_validacao(dir_art, metodos=("popularidade",))
    assert rel["n_suspeitos"] == 5
    assert rel["n_consultas_val"] == 2
    assert rel["consultas_gabarito_suspeito"] == 1

    pop = rel["metodos"]["popularidade"]
    assert pop["ocorrencias_top10"] == 2
    assert pop["consultas_com_suspeito_top10"] == 2
    assert pop["itens_unicos_top10"] == 1
    assert pop["ocorrencias_top100"] == 4
    assert pop["itens_unicos_top100"] == 2


def test_validar_suspeitos_rejeita_duplicata_e_origem_invalida() -> None:
    df_dup = pd.DataFrame(
        [
            {"parent_asin": "A1", "motivo": "m1", "origem": "regra"},
            {"parent_asin": "A1", "motivo": "m2", "origem": "manual"},
        ]
    )
    with pytest.raises(ValueError, match="duplicado"):
        validar_suspeitos(df_dup)

    df_orig = pd.DataFrame(
        [{"parent_asin": "A1", "motivo": "m1", "origem": "outra"}]
    )
    with pytest.raises(ValueError, match="origem"):
        validar_suspeitos(df_orig)
