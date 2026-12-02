"""Partes do reranker que não precisam de GPU: formato dos pares, lotes, reordenação."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.neural.finetune_reranker import mini_lotes_de_grupos
from src.neural.reranker import Pareador, lotes_por_orcamento, metricas, posicao_alvo, reordenar


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3", local_files_only=True)
    except OSError:
        pytest.skip("tokenizador do bge-reranker-v2-m3 não está no cache")


def test_par_respeita_limites_e_formato(tok):
    p = Pareador(tok, {"q": "great racing game " * 200}, {"d": "Forza Horizon open world " * 500},
                 max_q=16, max_tokens=64)
    ids = p.par("q", "d")
    assert len(ids) == 64
    assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
    assert ids[17] == tok.sep_token_id and ids[18] == tok.sep_token_id   # <s> + 16 da review + </s></s>


def test_lotes_por_orcamento_cobrem_tudo_uma_vez():
    tam = np.array([10, 300, 50, 300, 7])
    lotes = lotes_por_orcamento(tam, 600)
    assert sorted(np.concatenate(lotes).tolist()) == list(range(5))
    assert all(len(l) * tam[l].max() <= 600 or len(l) == 1 for l in lotes)


def test_mini_lotes_de_grupos_inteiros():
    tam = np.array([[8, 100], [8, 900], [8, 50], [8, 400]])
    lotes = mini_lotes_de_grupos(tam, 8 * 1000)
    assert sorted(np.concatenate(lotes).tolist()) == [0, 1, 2, 3]
    for l in lotes:
        assert len(l) * 8 * tam[l, 1].max() <= 8000 or len(l) == 1


def test_reordenar_e_metricas():
    cand = pd.DataFrame({"query_id": ["q1"] * 3, "parent_asin": ["A", "B", "C"], "posicao": [1, 2, 3], "score": 1.0})
    res = reordenar(cand, np.array([0.1, 0.9, 0.1]))
    assert res["parent_asin"].tolist() == ["B", "A", "C"]             # empate A x C: 1ª etapa decide
    gab = pd.DataFrame({"query_id": ["q1"], "parent_asin": ["B"]})
    assert metricas(posicao_alvo(res, gab))["mrr@10"] == 1.0
    assert metricas(posicao_alvo(cand, gab))["mrr@10"] == 0.5
