"""Partes do experimento I03 que dá para conferir à mão."""
import numpy as np
import scipy.sparse as sp

from src.avaliacao import variacoes as v


def test_top_k_desempata_pelo_menor_indice_e_marca_sem_resultado():
    s = np.zeros((1, 400), np.float32)
    s[0, [7, 3, 250]] = [1.0, 1.0, 2.0]
    t = v.top_k(s)
    assert t[0, :3].tolist() == [250, 3, 7]
    assert (t[0, 3:] == -1).all() and t.shape == (1, v.K)


def test_radical_tira_so_o_plural():
    assert [v.radical(p) for p in ("games", "stories", "boss", "bonus", "game")] == ["game", "story", "boss", "bonus", "game"]


def test_por_tamanho_segue_a_formula_do_bm25():
    M = sp.csr_matrix(np.array([[2, 0], [1, 5], [0, 0]], np.float32))       # tamanhos 2 e 6, média 4 (sem o vazio)
    r = v.por_tamanho(M, 0.5).toarray()
    assert np.allclose(r, [[2 / 0.75, 0], [1 / 1.25, 5 / 1.25], [0, 0]])
