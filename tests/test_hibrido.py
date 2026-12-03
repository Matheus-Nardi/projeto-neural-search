"""Testes da busca híbrida por RRF (T07), com rankings calculados à mão."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.busca.hibrido import BuscadorHibrido, ajustar, fundir, rrf
from src.contratos import Resultado, validar_dataframe


def _res(qid: str, asins: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"query_id": qid, "parent_asin": asins,
                         "posicao": range(1, len(asins) + 1), "score": 1.0})


def test_rrf_calculado_a_mao():
    # c = 1:  A: 1/2 + 1/4 = 0,75 | B: 1/3 + 1/2 = 0,8333 | C: 1/4 | D: 1/3
    lex = _res("q1", ["A", "B", "C"])
    neu = _res("q1", ["B", "D", "A"])
    out = rrf([lex, neu], c=1)
    assert out["parent_asin"].tolist() == ["B", "A", "D", "C"]
    assert out["posicao"].tolist() == [1, 2, 3, 4]
    assert out["score"].tolist() == pytest.approx([1 / 3 + 1 / 2, 1 / 2 + 1 / 4, 1 / 3, 1 / 4])
    validar_dataframe(out, "resultados")


def test_peso_muda_a_ordem():
    lex = _res("q1", ["A", "B"])
    neu = _res("q1", ["B", "A"])
    # pesos iguais: empate exato, desempate por parent_asin
    assert rrf([lex, neu], c=60)["parent_asin"].tolist() == ["A", "B"]
    # peso 2 no neural: B vence
    assert rrf([lex, neu], c=60, pesos=[1, 2])["parent_asin"].tolist() == ["B", "A"]


def test_corta_em_k_por_consulta_e_isola_consultas():
    lex = pd.concat([_res("q1", list("ABCDE")), _res("q2", list("XYZ"))])
    neu = pd.concat([_res("q1", list("EDCBA")), _res("q2", list("ZYW"))])
    out = rrf([lex, neu], c=60, k=3)
    assert out.groupby("query_id").size().to_dict() == {"q1": 3, "q2": 3}
    assert set(out.loc[out["query_id"] == "q2", "parent_asin"]) <= {"X", "Y", "Z", "W"}


def test_fundir_online_igual_ao_lote():
    lex = _res("q1", ["A", "B", "C"])
    neu = _res("q1", ["B", "D", "A"])
    lote = rrf([lex, neu], c=1)
    online = fundir([[Resultado(r.parent_asin, r.posicao, r.score) for r in df.itertuples()]
                     for df in (lex, neu)], c=1)
    assert [r.parent_asin for r in online] == lote["parent_asin"].tolist()


class _Fixo:
    def __init__(self, nome, asins):
        self.nome, self.asins = nome, asins

    def buscar(self, consulta, k):
        return [Resultado(a, i + 1, 1.0) for i, a in enumerate(self.asins[:k])]


def test_buscador_hibrido():
    h = BuscadorHibrido([_Fixo("l", ["A", "B", "C"]), _Fixo("n", ["B", "D", "A"])], c=1)
    assert [r.parent_asin for r in h.buscar("x", 2)] == ["B", "A"]


def test_ajustar_escolhe_na_metade_a():
    rng = np.random.default_rng(0)
    n = 40
    cons = pd.DataFrame({"query_id": [f"q{i:02d}" for i in range(n)],
                         "parent_asin": ["ALVO"] * n, "timestamp": range(n)})
    outros = [f"I{j}" for j in range(30)]
    lex, neu = [], []
    for q in cons["query_id"]:
        a = list(rng.permutation(outros)[:20])
        b = list(rng.permutation(outros)[:20])
        a.insert(int(rng.integers(0, 20)), "ALVO")
        b.insert(int(rng.integers(0, 5)), "ALVO")
        lex.append(_res(q, a))
        neu.append(_res(q, b))
    grade, conf = ajustar([pd.concat(lex), pd.concat(neu)], ["lex", "neu"], cons,
                          grade_c=(1, 60), grade_peso=(1.0, 2.0))
    assert len(grade) == 2 + 4
    assert conf["escolhida"]["c"] in (1.0, 60.0)
    assert conf["melhor_isolado"] in ("lex", "neu")
