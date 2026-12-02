"""Testes do benchmark exata × ANN com vetores sintéticos (sem Qdrant)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("faiss")

from src.ann import benchmark as b  # noqa: E402
from src.contratos import validar_dataframe  # noqa: E402


def _artefatos(tmp_path, n_itens=600, n_q=80, dim=32):
    rng = np.random.default_rng(0)
    d = rng.normal(size=(n_itens, dim)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = d[rng.choice(n_itens, n_q)] + 0.3 * rng.normal(size=(n_q, dim)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    v = tmp_path / "vetores"
    v.mkdir()
    np.save(v / "sint_catalogo.npy", d)
    np.save(v / "sint_val.npy", q.astype(np.float32))
    asins = [f"J{i:04d}" for i in range(n_itens)]
    pd.DataFrame({"id": asins}).to_parquet(v / "sint_catalogo_ids.parquet")
    pd.DataFrame({"id": [f"q{i}" for i in range(n_q)]}).to_parquet(v / "sint_val_ids.parquet")
    pd.DataFrame({"query_id": [f"q{i}" for i in range(n_q)], "parent_asin": asins[:n_q]}).to_parquet(
        tmp_path / "consultas_val.parquet")


def test_ann_recall_basico():
    e = np.array([[1, 2, 3, 4]])
    assert b.ann_recall(e, e, 4) == 1.0
    assert b.ann_recall(np.array([[1, 2, 9, 8]]), e, 4) == 0.5
    assert b.ann_recall(np.array([[1, -1, -1, -1]]), e, 4) == 0.25


def test_flat_contra_ele_mesmo_e_contrato(tmp_path):
    _artefatos(tmp_path)
    df = b.rodar("sint", 50, nlist=8, m_pq=8, m_hnsw=8, ef_construcao=40, com_qdrant=False, art=tmp_path)
    flat = df[df["indice"].str.startswith("Flat")]
    assert (flat["ann_recall"] == 1.0).all()
    hnsw = df[df["indice"].str.startswith("HNSW") & (df["valor_parametro"] == 512)]
    assert (hnsw["ann_recall"] > 0.95).all()
    ivf_tudo = df[df["indice"].str.startswith("IVF (") & (df["valor_parametro"] == 64)]   # nprobe >= nlist = exata
    assert (ivf_tudo["ann_recall"] == 1.0).all()
    contrato = df.drop(columns=["recall100_relevancia", "ndcg10_relevancia"])
    validar_dataframe(contrato, "ann")
    assert set(df["k"]) == {10, 100}
